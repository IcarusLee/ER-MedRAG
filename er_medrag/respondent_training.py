import json
import random
import tempfile
from pathlib import Path

from .data import ARTIFACTS, RESPONDENT_ADAPTER, RESPONDENT_SFT, ROOT, Question
from .extractor import FIELDS
from .respondent import YES_NO_CHOICES, answer_messages, answer_tokens, choice_logits
from .training import load_training_samples, model_path, train_adapter

WARMUP_STEPS = 40
GROUP_STEPS = 16
GROUP_SIZE = 6
SAMPLE_TEMPERATURE = 1.8
KL_WEIGHT = 0.025


def prepare_respondent():
    med, pubmed = load_training_samples()
    splits = {"train": med[:-4] + pubmed[:-3], "valid": med[-4:] + pubmed[-3:]}
    RESPONDENT_SFT.mkdir(parents=True, exist_ok=True)
    rng = random.Random(42)
    rollout_rows = []
    for split, samples in splits.items():
        records = []
        examples = [sample for sample in samples if sample.answer is not None]
        for sample in examples:
            options = sample.question.options or YES_NO_CHOICES
            gold = (options[sample.answer] if sample.question.options
                    else sample.answer.capitalize())
            for distractors in (0, 2) if split == "train" else (2,):
                texts = list(options.values())
                if distractors and split == "train":
                    rng.shuffle(texts)
                choices = dict(zip(options, texts, strict=True))
                answer = next(key for key, text in choices.items() if text == gold)
                others = [item for item in examples if item is not sample]
                evidence = [sample.triplet, *(s.triplet for s in rng.sample(others, distractors))]
                rng.shuffle(evidence)
                rows = [dict(zip(FIELDS, values, strict=True)) for values in evidence]
                question = Question(sample.question.stem, choices)
                prompt = answer_messages(question, rows)
                records.append({"messages": [*prompt, {"role": "assistant", "content": answer}]})
                if split == "train" and distractors:
                    rollout_rows.append((prompt, tuple(choices), answer))
        with (RESPONDENT_SFT / f"{split}.jsonl").open("w", encoding="utf-8") as stream:
            for record in records:
                stream.write(json.dumps(record, ensure_ascii=False) + "\n")
        print(f"respondent {split}: {len(examples)} questions, {len(records)} prompts", flush=True)
    return rollout_rows


def refine_with_grpo(weights, adapter_path, rows):
    import mlx.core as mx
    import mlx.nn as nn
    import mlx.optimizers as optim
    from mlx.utils import tree_flatten
    from mlx_lm import load
    from mlx_lm.tuner.utils import load_adapters

    model, tokenizer = load(weights)
    model.freeze()
    load_adapters(model, str(adapter_path))
    model.train()
    mx.random.seed(43)
    optimizer = optim.Adam(learning_rate=4e-6)
    rng = random.Random(43)
    chosen = rng.sample(rows, GROUP_STEPS)
    rollouts = []
    for messages, choices, answer in chosen:
        token_ids, option_ids = answer_tokens(tokenizer, messages, choices)
        prompt = mx.array([token_ids])
        options = mx.array(option_ids)
        reference = mx.stop_gradient(nn.log_softmax(
            choice_logits(model, prompt, options) / SAMPLE_TEMPERATURE
        ))
        mx.eval(reference)
        rollouts.append((prompt, options, choices.index(answer), reference))

    def group_loss(policy, prompt, options, actions, old, advantages, reference):
        log_probs = nn.log_softmax(choice_logits(policy, prompt, options) / SAMPLE_TEMPERATURE)
        ratio = mx.exp(log_probs[actions] - old)
        clipped = mx.clip(ratio, 0.8, 1.2)
        objective = mx.minimum(ratio * advantages, clipped * advantages).mean()
        kl = (mx.exp(log_probs) * (log_probs - reference)).sum()
        return -objective + KL_WEIGHT * kl

    loss_and_grad = nn.value_and_grad(model, group_loss)
    updates = 0
    with (adapter_path / "grpo.log").open("w", encoding="utf-8") as log:
        for step, (prompt, options, gold, reference) in enumerate(rollouts, 1):
            old_log_probs = mx.stop_gradient(nn.log_softmax(
                choice_logits(model, prompt, options) / SAMPLE_TEMPERATURE
            ))
            actions = mx.random.categorical(old_log_probs, num_samples=GROUP_SIZE)
            rewards = (actions == gold).astype(mx.float32)
            reward_mean = rewards.mean().item()
            if 0 < reward_mean < 1:
                advantages = mx.stop_gradient((rewards - reward_mean) / (rewards.std() + 1e-4))
                old_choices = mx.stop_gradient(old_log_probs[actions])
                for _ in range(2):
                    _, gradients = loss_and_grad(
                        model, prompt, options, actions, old_choices, advantages, reference,
                    )
                    optimizer.update(model, gradients)
                    mx.eval(model.trainable_parameters(), optimizer.state)
                    updates += 1
            line = f"GRPO group {step}/{GROUP_STEPS}  exact-match reward {reward_mean:.3f}  updates {updates}"
            print(line, flush=True)
            print(line, file=log, flush=True)
        print(f"Peak MLX memory: {mx.get_peak_memory() / 1e9:.3f} GB", file=log)
    if not updates:
        raise RuntimeError("GRPO 未抽到同时包含正确和错误回答的候选组。")
    mx.save_safetensors(str(adapter_path / "adapters.safetensors"),
                        dict(tree_flatten(model.trainable_parameters())))
    return updates


def train_respondent():
    rows = prepare_respondent()
    ARTIFACTS.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="respondent-", dir=ARTIFACTS) as stage:
        staged = Path(stage)
        train_adapter(RESPONDENT_SFT, staged, steps=WARMUP_STEPS, layers=4, learning_rate=1e-5)
        config_path = staged / "adapter_config.json"
        config = json.loads(config_path.read_text(encoding="utf-8"))
        updates = refine_with_grpo(model_path(), staged, rows)
        config["adapter_path"] = str(RESPONDENT_ADAPTER.relative_to(ROOT))
        config["grpo"] = {
            "groups": GROUP_STEPS, "group_size": GROUP_SIZE, "updates": updates,
            "temperature": SAMPLE_TEMPERATURE, "kl_weight": KL_WEIGHT,
        }
        config_path.write_text(json.dumps(config, ensure_ascii=False, indent=2) + "\n",
                               encoding="utf-8")
        RESPONDENT_ADAPTER.mkdir(exist_ok=True)
        for name in ("adapter_config.json", "adapters.safetensors", "train.log", "grpo.log"):
            (staged / name).replace(RESPONDENT_ADAPTER / name)
        print(f"已保存本地答题适配器：{RESPONDENT_ADAPTER.relative_to(ROOT)}", flush=True)
