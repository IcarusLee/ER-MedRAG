import json
import math
import re
import sqlite3
import tempfile
from collections import Counter
from contextlib import closing
from dataclasses import dataclass
from itertools import chain
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
ARTIFACTS = ROOT / "artifacts"
INDEX = ARTIFACTS / "index.sqlite3"
SFT = ARTIFACTS / "sft"
ADAPTER = ARTIFACTS / "adapter"
RESPONDENT_ADAPTER = ARTIFACTS / "respondent"
RESPONDENT_SFT = ARTIFACTS / "respondent_sft"
MODEL = "mlx-community/Qwen3.5-2B-4bit"
MODEL_REVISION = "674aaa7240b91e8012fcad5d791b7dfe5ba90207"

STOP_WORDS = set(
    "a an all are as at be been by can did do does during for from had has have he "
    "her here his how i in into is it its most of on or other our she such that the "
    "their then there these they this those to us was were what when where which who "
    "will with would following likely patient patients yes no maybe".split()
)
OPTION_LINE = re.compile(r"^\s*([A-Da-d])[.)：:]\s+(.+)$")


@dataclass(frozen=True)
class Paper:
    pmid: str
    title: str
    content: str


@dataclass(frozen=True)
class Passage:
    pmid: str
    title: str
    quote: str


@dataclass(frozen=True)
class Question:
    stem: str
    options: dict[str, str]

    @property
    def text(self):
        return "\n".join([self.stem, *(f"{key}. {text}" for key, text in self.options.items())])


def parse_question(text):
    if not isinstance(text, str) or not text.strip() or len(text) > 2500:
        raise ValueError("请输入 1–2500 个字符的英文题目。")
    stem = []
    options = {}
    for line in text.strip().splitlines():
        match = OPTION_LINE.match(line)
        if match:
            letter = match[1].upper()
            if letter in options:
                raise ValueError("选项字母不能重复。")
            options[letter] = match[2].strip()
        elif line.strip():
            stem.append(line.strip())
    if not stem:
        raise ValueError("请输入题干。")
    return Question(" ".join(stem), options)


def normalize(text):
    return " ".join(text.split())


def jsonl(path):
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def pubmedqa(filename):
    return load_json(DATA / "PubMedQA" / filename)


def mcqa_question(record):
    return Question(record["question"], {k: record[f"op{k.lower()}"] for k in "ABCD"})


def source_papers():
    shards = sorted((ROOT / "RAG/pubmed/chunk").glob("pubmed*.jsonl"))
    if len(shards) != 3:
        raise ValueError("请在 RAG/pubmed/chunk 中保留三个 PubMed 分片。")
    for record in chain.from_iterable(jsonl(path) for path in shards):
        if record["content"].strip():
            yield Paper(str(record["PMID"]), record["title"], record["content"])
    samples = pubmedqa("ori_pqal.json")
    for pmid, record in samples.items():
        yield Paper(pmid, record["QUESTION"], "\n".join(record["CONTEXTS"]))


def build_index():
    ARTIFACTS.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=ARTIFACTS) as directory:
        staged = Path(directory) / INDEX.name
        with closing(sqlite3.connect(staged)) as db, db:
            db.execute(
                "CREATE VIRTUAL TABLE papers USING fts5("
                "pmid UNINDEXED, title, content, tokenize='porter unicode61')"
            )
            seen = set()
            for paper in source_papers():
                if paper.pmid not in seen:
                    db.execute("INSERT INTO papers VALUES (?, ?, ?)",
                               (paper.pmid, paper.title, paper.content))
                    seen.add(paper.pmid)
        staged.replace(INDEX)
    return len(seen)


def tokens(text):
    return set(word for word in re.findall(r"[a-z]+", text.lower())
               if len(word) > 2 and word not in STOP_WORDS)


def windows(content):
    # Keep each window a contiguous span so the UI can show the source verbatim.
    for paragraph in content.splitlines():
        sentences = re.split(r"(?<=[.!?])\s+(?=[A-Z])", normalize(paragraph))
        for i, sentence in enumerate(sentences):
            if sentence:
                yield sentence[:1200].rstrip()
                if i + 1 < len(sentences):
                    yield f"{sentence} {sentences[i + 1]}"[:1200].rstrip()


def retrieve(question, index=INDEX):
    question_terms = tokens(question.stem)
    option_terms = tokens(" ".join(question.options.values()))
    query_terms = question_terms | option_terms
    if not query_terms:
        return []

    expression = " OR ".join(f'"{term}"' for term in sorted(query_terms))
    with closing(sqlite3.connect(f"{index.resolve().as_uri()}?mode=ro", uri=True)) as db:
        papers = [Paper(*row) for row in db.execute(
            "SELECT pmid, title, content FROM papers WHERE papers MATCH ? "
            "ORDER BY bm25(papers, 0, 2, 1), pmid LIMIT 12",
            (expression,),
        )]

    candidates = [[(window, tokens(window)) for window in windows(paper.content)]
                  for paper in papers]
    frequencies = Counter(term for group in candidates for _, terms in group for term in terms)
    total = sum(map(len, candidates))
    weights = {
        term: (2 if term in option_terms else 1) * math.log1p(total / (1 + frequencies[term]))
        for term in query_terms
    }

    def score(terms):
        return sum(weights[term] for term in sorted(terms & query_terms)) / math.sqrt(max(1, len(terms)))

    passages = []
    for paper, group in zip(papers, candidates, strict=True):
        if group:
            quote, terms = max(group, key=lambda item: score(item[1]))
            if terms & query_terms and quote in normalize(paper.content):
                passages.append(Passage(paper.pmid, paper.title, quote))
    return passages


def examples():
    return load_json(DATA / "examples.json")
