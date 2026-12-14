import json
import re
from dataclasses import asdict

from .data import ADAPTER, normalize, retrieve, tokens

INSTRUCTION = (
    "Extract one concise evidence triplet from the excerpt that helps answer the question. "
    "Use only facts stated in the excerpt. Retain population, uncertainty, and negation "
    "when applicable. Preserve medical terms and do not turn association into causation. "
    'Return JSON only with keys "condition", "relation", "conclusion". '
    "If the excerpt contains no useful fact for answering the question, return {}."
)
FIELDS = ("condition", "relation", "conclusion")
GROUNDING = (
    " Copy a short phrase verbatim from the excerpt for each of condition and conclusion. "
    "The relation can be paraphrased but must be directly asserted by the excerpt. "
    "Use the question only to decide relevance. When the excerpt reports a study result, "
    "prefer its main result over secondary measures. If the question asks about an "
    "association, report the association stated in the excerpt without asking for causality."
)


def extraction_messages(question, excerpt):
    return [
        {"role": "system", "content": INSTRUCTION},
        {"role": "user", "content": f"Question:\n{question.text}\n\nExcerpt:\n{excerpt}"},
    ]


def json_object(text):
    text = text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.IGNORECASE)
    result = json.loads(text)
    if not isinstance(result, dict):
        raise ValueError("Model output must be a JSON object")
    return result


def parse_triplet(text):
    try:
        value = json_object(text)
    except ValueError:
        return None
    if not all(isinstance(value.get(field), str) and 0 < len(value[field].strip()) <= 450
               for field in FIELDS):
        return None
    return {field: normalize(value[field]) for field in FIELDS}


class Extractor:
    def __init__(self, model_path):
        from mlx_lm import generate, load
        from mlx_lm.sample_utils import make_sampler

        if not (ADAPTER / "adapters.safetensors").is_file():
            raise FileNotFoundError("找不到训练适配器，请先运行 train。")
        self.model, self.tokenizer = load(model_path, adapter_path=str(ADAPTER))
        self.generate = generate
        self.sampler = make_sampler(temp=0)

    def extract(self, question, *, triplet_limit=None):
        result = []
        passages = retrieve(question)
        for passage in passages:
            messages = extraction_messages(question, passage.quote)
            messages[0]["content"] += GROUNDING
            prompt = self.tokenizer.apply_chat_template(
                messages,
                tokenize=False, add_generation_prompt=True, enable_thinking=False,
            )
            text = self.generate(self.model, self.tokenizer, prompt=prompt,
                                 sampler=self.sampler, max_tokens=140)
            triplet = parse_triplet(text)
            source_terms = tokens(f"{passage.title} {passage.quote}")
            if triplet and all(
                (terms := tokens(triplet[field])) and terms <= source_terms
                for field in ("condition", "conclusion")
            ):
                result.append({"id": f"T{len(result) + 1}", **triplet, **asdict(passage)})
                if len(result) == triplet_limit:
                    break
        return {"triplets": result, "passages": [asdict(passage) for passage in passages]}
