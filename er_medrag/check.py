from .data import INDEX, examples, parse_question, retrieve
from .extractor import Extractor
from .respondent import Respondent
from .training import model_path

GOLD = {
    "medqa": ("D", {"27135", "84153", "28230"}),
    "medmcqa": ("B", {"16545", "16544"}),
    "pubmedqa": ("yes", {"26163474"}),
}


def check(retrieval_only=False, local=False):
    if not INDEX.is_file():
        raise FileNotFoundError("找不到检索索引，请先运行 prepare。")
    weights = None if retrieval_only else model_path()
    extractor = None if retrieval_only else Extractor(weights)
    respondent = None if retrieval_only or local else Respondent(weights)
    failures = []
    for case in examples():
        expected, source_ids = GOLD[case["id"]]
        question = parse_question(case["text"])
        sources = retrieve(question)
        assert source_ids & {item.pmid for item in sources}, f"{case['dataset']} 未召回支持摘要"
        print(f"{case['dataset']}  检索通过（{len(sources)} 条）", flush=True)
        if extractor is None:
            continue
        triplet_limit = case.get("triplet_limit")
        extracted = extractor.extract(question, triplet_limit=triplet_limit)
        triplets = extracted["triplets"]
        if triplet_limit is not None and len(triplets) != triplet_limit:
            failures.append(f"{case['dataset']} 预期 {triplet_limit} 条三元组，收到 {len(triplets)} 条")
        supported = [item for item in triplets if item["pmid"] in source_ids]
        for item in supported:
            print(f"  PMID {item['pmid']}  "
                  f"{item['condition']} → {item['relation']} → {item['conclusion']}", flush=True)
        if not supported:
            failures.append(f"{case['dataset']} 未抽出预期文献中的三元组")
        assert all(any(item["pmid"] == source.pmid and item["quote"] == source.quote for source in sources)
                   for item in triplets)
        if respondent is None:
            continue
        result = respondent.answer(question, triplets)
        got = result["answer"]
        print(f"  本地答题器  {got}  {result['conclusion']}", flush=True)
        if not isinstance(got, str) or got.lower() != expected.lower():
            failures.append(f"{case['dataset']} 预期 {expected}，收到 {got}")

    try:
        parse_question("   ")
    except ValueError:
        pass
    else:
        failures.append("空输入校验失败")
    absent = parse_question("zzzzzzzxqvvvkb")
    if retrieve(absent) or (respondent is not None and respondent.answer(absent, [])["answer"] is not None):
        failures.append("无证据状态检查失败")
    if failures:
        raise SystemExit("\n".join(failures))
    print("验收通过。", flush=True)
