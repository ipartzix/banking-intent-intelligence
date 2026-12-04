# src/banking_intent/encode.py

from banking_intent.prompt import make_prompt

IGNORE = -100


def tokenize_example(
    tokenizer, text: str, label_name: str, max_len: int = 256
) -> dict[str, list[int]]:
    prompt_ids = tokenizer(make_prompt(text), add_special_tokens=False)["input_ids"]
    answer_ids = tokenizer(
        " " + label_name + tokenizer.eos_token, add_special_tokens=False
    )["input_ids"]

    input_ids = (prompt_ids + answer_ids)[:max_len]
    labels = ([IGNORE] * len(prompt_ids) + answer_ids)[:max_len]
    return {
        "input_ids": input_ids,
        "attention_mask": [1] * len(input_ids),
        "labels": labels,
    }
