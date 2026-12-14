"""Fetch the public sources needed for the index on a fresh clone."""

import hashlib
import shutil
import tempfile
from pathlib import Path
from urllib.request import urlopen

from .data import DATA, ROOT

PUBMED = "https://huggingface.co/datasets/MedRAG/pubmed/resolve/33da3593d5756bc04c8909f170003c0b14197957/chunk"
PUBMEDQA = "https://raw.githubusercontent.com/pubmedqa/pubmedqa/1f00b98d5cc626844bf8c4ca513b6e62c40071ec/data"
SHARDS = {
    "pubmed23n0001.jsonl": "6bd70117f34f7293a7e6e017b2abd3bd2fd0a508abfed4d9613d7616d599afca",
    "pubmed23n0002.jsonl": "9cc02c8d9f4754e90f026c95efc334e51b2905d9b35a89f0e1d93852c86cb618",
    "pubmed23n0003.jsonl": "bbcda43c42597be00b67f5a9fbac9faff376a2d23c2aff3baf899701da503533",
}


def fetch(base, path, expected):
    if path.is_file():
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    print(f"正在下载 {path.name}…", flush=True)
    with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
        staged = Path(tmp) / path.name
        with urlopen(f"{base}/{path.name}", timeout=90) as src, staged.open("wb") as dst:
            shutil.copyfileobj(src, dst)
        with staged.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
                raise OSError(f"{path.name} 校验失败，请重试。")
        staged.replace(path)


def ensure_corpus():
    fetch(PUBMEDQA, DATA / "PubMedQA/ori_pqal.json",
          "8b3276be8942ebbd77f3ddcda12c1749bf0e490045a736fd8438ee40cf37a41d")
    for name, digest in SHARDS.items():
        fetch(PUBMED, ROOT / "RAG/pubmed/chunk" / name, digest)
