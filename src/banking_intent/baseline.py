# src/banking_intent/baseline.py

from pathlib import Path

from banking_intent.data import read_jsonl


def build_system_instruction(labels: list[str]) -> str:
    return (
        "You classify banking customer messages. Choose exactly one intent "
        "from the list below and reply with only the intent name.\n\n"
        "Intents:\n" + "\n".join(labels)
    )


def normalize(reply: str, labels: list[str]) -> str | None:
    cleaned = reply.strip().strip("`'\" .")
    lookup = {label.lower(): label for label in labels}
    return lookup.get(cleaned.lower())


def load_done(path: Path) -> set[int]:
    if not path.exists():
        return set()
    return {row["id"] for row in read_jsonl(path)}
