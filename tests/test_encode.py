# test/test_encode.py

import pytest
from transformers import AutoTokenizer

from banking_intent.encode import IGNORE, tokenize_example
from banking_intent.prompt import make_prompt


@pytest.fixture(scope="module")
def tok():
    return AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B")


def test_only_label_is_scored(tok):
    text = "My card has not arrived yet"
    ex = tokenize_example(tok, text, "card_arrival")
    kept = [x for x in ex["labels"] if x != IGNORE]
    assert tok.decode(kept) == " card_arrival" + tok.eos_token


def test_prompt_is_fully_masked(tok):
    text = "My card has not arrived yet"
    ex = tokenize_example(tok, text, "card_arrival")
    n = len(tok(make_prompt(text), add_special_tokens=False)["input_ids"])
    assert set(ex["labels"][:n]) == {IGNORE}
    assert IGNORE not in ex["labels"][n:]


def test_lengths_agree_and_truncate(tok):
    text = "My card has not arrived yet"
    ex = tokenize_example(tok, text, "card_arrival")
    assert len(ex["input_ids"]) == len(ex["labels"]) == len(ex["attention_mask"])

    short = tokenize_example(tok, text, "card_arrival", max_len=10)
    assert len(short["input_ids"]) == 10
    assert len(short["labels"]) == 10
    assert len(short["attention_mask"]) == 10
