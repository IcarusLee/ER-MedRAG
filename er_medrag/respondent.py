from .data import RESPONDENT_ADAPTER, Question
from .extractor import FIELDS

MODEL_LABEL = "Qwen3.5"
YES_NO_CHOICES = {"A": "Yes", "B": "No", "C": "Maybe"}
YES_NO_DISPLAY = {"Yes": "是", "No": "否", "Maybe": "证据不确定"}
INSTRUCTION = (
    "Answer the medical question by choosing the best option. Consider the evidence "
    "triplets that are relevant to the exact question, and ignore distractors. "
    "Carefully read questions asking for an exception or a negative result. "
    "For questions about an association, a reported association supports Yes. "
    "Output only the option letter."
)


def answer_messages(question, triplets):
    choices = question.options or YES_NO_CHOICES
    options = "\n".join(f"{key}. {value}" for key, value in choices.items())
    evidence = "\n".join(" → ".join(item[field] for field in FIELDS) for item in triplets)
    return [
        {"role": "system", "content": INSTRUCTION},
        {"role": "user", "content": (
            f"Question:\n{question.stem}\n\nChoices:\n{options}\n\nEvidence triplets:\n{evidence}"
        )},
    ]


def answer_tokens(tokenizer, messages, choices):
    prompt = tokenizer.apply_chat_template(
        messages, tokenize=True, return_dict=False, add_generation_prompt=True,
        enable_thinking=False,
    )
    option_ids = []
    for key in choices:
        tokens = tokenizer.encode(key, add_special_tokens=False)
        if len(tokens) != 1:
            raise ValueError(f"Expected one answer token for {key}.")
        option_ids.append(tokens[0])
    return prompt, option_ids


def choice_logits(model, prompt, option_ids):
    import mlx.core as mx

    logits = model(prompt)[0, -1]
    return logits[option_ids].astype(mx.float32)


def evidence_fields(triplets):
    rows = []
    for item in triplets:
        if not isinstance(item, dict):
            raise ValueError("三元组格式错误，请重新查询。")
        fields = {field: item.get(field) for field in FIELDS}
        if any(not isinstance(value, str) or not 0 < len(value.strip()) <= 450
               for value in fields.values()):
            raise ValueError("三元组格式错误，请重新查询。")
        rows.append(fields)
    return rows


class Respondent:
    def __init__(self, model_path, adapter_path=RESPONDENT_ADAPTER):
        from mlx_lm import load

        if not (adapter_path / "adapters.safetensors").is_file():
            raise FileNotFoundError("找不到答题适配器，请先运行 train-respondent。")
        self.model, self.tokenizer = load(model_path, adapter_path=str(adapter_path))

    def option_log_probs(self, question: Question, triplets):
        import mlx.core as mx
        import mlx.nn as nn

        choices = question.options
        prompt, option_ids = answer_tokens(
            self.tokenizer, answer_messages(question, triplets), choices,
        )
        logits = choice_logits(self.model, mx.array([prompt]), mx.array(option_ids))
        return nn.log_softmax(logits).tolist()

    def answer(self, question, triplets):
        if not triplets:
            return {"answer": None, "conclusion": "本地语料没有提供可用的相关证据。",
                    "model": None}
        evidence = evidence_fields(triplets)
        choices = question.options or YES_NO_CHOICES
        labels = list(choices)
        scores = dict.fromkeys(labels, 0.0)
        # Score each answer in every position and map the scores back to the input labels.
        for offset in range(len(labels)):
            order = labels[offset:] + labels[:offset]
            rotated = Question(question.stem, dict(zip(
                labels, (choices[key] for key in order), strict=True,
            )))
            for key, score in zip(order, self.option_log_probs(rotated, evidence), strict=True):
                scores[key] += score
        label = max(scores, key=scores.get)
        if question.options:
            answer, selected = label, question.options[label]
        else:
            answer = YES_NO_CHOICES[label]
            selected = YES_NO_DISPLAY[answer]
        return {"answer": answer, "conclusion": selected, "model": MODEL_LABEL}
