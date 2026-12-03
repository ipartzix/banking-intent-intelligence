# src/banking_intent/prompt.py

PROMPT = (
    "Classify the banking customer message into one intent.\nMessage: {text}\nIntent:"
)


def make_prompt(text: str) -> str:
    return PROMPT.format(text=text.strip())
