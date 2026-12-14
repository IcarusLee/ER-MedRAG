import csv
import json
import random
import subprocess
import sys
from dataclasses import dataclass
from itertools import islice
from pathlib import Path

from .data import (
    ADAPTER, DATA, MODEL, MODEL_REVISION, ROOT, SFT, Question,
    jsonl, mcqa_question, normalize, pubmedqa,
)
from .extractor import FIELDS, extraction_messages


@dataclass(frozen=True)
class AnnotatedEvidence:
    question: Question
    excerpt: str
    triplet: list[str]
    answer: str | None


def load_training_samples():
    with (ROOT / "training/medmcqa.tsv").open(encoding="utf-8") as stream:
        med_annotations = [(int(line), triplet)
                           for line, *triplet in csv.reader(stream, delimiter="\t")]
    med_records = list(islice(jsonl(DATA / "MedMCQA/train.json"),
                             max(line for line, _ in med_annotations)))
    med_samples = []
    for line, triplet in med_annotations:
        record = med_records[line - 1]
        answer = "ABCD"[record["cop"] - 1] if record["choice_type"] == "single" else None
        med_samples.append(AnnotatedEvidence(
            mcqa_question(record), normalize(record["exp"]), triplet, answer,
        ))

    pqa_records = pubmedqa("ori_pqal.json")
    test_ids = set((ROOT / "training/pubmedqa_test_ids.txt").read_text().splitlines())
    pqa_samples = []
    with (ROOT / "training/pubmedqa.tsv").open(encoding="utf-8") as stream:
        for pmid, paragraph, *triplet in csv.reader(stream, delimiter="\t"):
            if pmid in test_ids:
                raise ValueError(f"Training annotation uses held-out PMID {pmid}.")
            record = pqa_records[pmid]
            pqa_samples.append(AnnotatedEvidence(
                Question(record["QUESTION"], {}), normalize(record["CONTEXTS"][int(paragraph)]),
                triplet, record["final_decision"],
            ))

    return med_samples, pqa_samples


def prepare_sft():
    med, pqa = load_training_samples()
    SFT.mkdir(parents=True, exist_ok=True)
    rng = random.Random(42)
    for split, first, second, negatives in [
        ("train", med[:-4], pqa[:-3], 6),
        ("valid", med[-4:], pqa[-3:], 1),
    ]:
        rows = [(item.question, item.excerpt, item.triplet) for item in first + second]
        for i in range(negatives):
            rows.append((first[i].question, second[i].excerpt, []))
        rng.shuffle(rows)
        with (SFT / f"{split}.jsonl").open("w", encoding="utf-8") as stream:
            for question, excerpt, triplet in rows:
                messages = extraction_messages(question, excerpt)
                labels = dict(zip(FIELDS, triplet, strict=True)) if triplet else {}
                messages.append({"role": "assistant", "content": json.dumps(labels, ensure_ascii=False)})
                stream.write(json.dumps({"messages": messages}, ensure_ascii=False) + "\n")
        print(f"{split}: {len(rows)} rows")


def model_path():
    from huggingface_hub import snapshot_download

    options = dict(
        repo_id=MODEL, revision=MODEL_REVISION, cache_dir=ROOT / ".cache/huggingface/hub",
        allow_patterns=["*.json", "*.jinja", "*.safetensors", "*.txt", "*.model"],
    )
    try:
        cached = Path(snapshot_download(**options, local_files_only=True))
    except OSError:
        cached = None
    if cached and all((cached / name).is_file() for name in
                      ("config.json", "tokenizer.json", "model.safetensors")):
        return str(cached)
    return snapshot_download(**options)


def train_adapter(data_path, adapter_path, *, steps, layers, learning_rate, checkpointing=False):
    weights = model_path()
    adapter_path.mkdir(parents=True, exist_ok=True)
    command = [
        sys.executable, "-u", "-m", "mlx_lm", "lora", "--model", weights,
        "--train", "--mask-prompt", "--data", str(data_path), "--adapter-path", str(adapter_path),
        "--batch-size", "1", "--max-seq-length", "768", "--num-layers", str(layers),
        "--iters", str(steps), "--seed", "42", "--learning-rate", str(learning_rate),
        "--steps-per-report", "10", "--steps-per-eval", "30", "--val-batches", "8",
        "--save-every", str(steps + 1),
    ]
    if checkpointing:
        command.append("--grad-checkpoint")
    with (adapter_path / "train.log").open("w", encoding="utf-8") as log:
        with subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                              text=True, bufsize=1) as child:
            for line in child.stdout:
                log.write(line.replace(f"{ROOT}/", ""))
                log.flush()
                print(line, end="", flush=True)
            status = child.wait()
        if status:
            raise SystemExit(status)
    # MLX does not use the training model path when loading adapters for inference.
    config_path = adapter_path / "adapter_config.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    config["model"] = f"{MODEL}@{MODEL_REVISION}"
    config["data"] = str(data_path.relative_to(ROOT))
    config["adapter_path"] = str(adapter_path.relative_to(ROOT))
    config_path.write_text(json.dumps(config, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def train():
    train_adapter(SFT, ADAPTER, steps=120, layers=8, learning_rate=1e-5, checkpointing=True)
