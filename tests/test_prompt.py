# tests/test_prompt.py
from banking_intent.prompt import make_prompt


def test_make_prompt_exact():
    expected = (
        "Classify the banking customer message into one intent.\n"
        "Message: hello\n"
        "Intent:"
    )
    assert make_prompt("  hello ") == expected
