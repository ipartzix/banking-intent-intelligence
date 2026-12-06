# scripts/rescore.py
import json
from pathlib import Path

from banking_intent.data import read_jsonl, write_jsonl
from banking_intent.labels import canonicalize


def rescore_file(pred_path: Path, labels: list[str]) -> dict:
    label_set = set(labels)
    rows = read_jsonl(pred_path)
    for r in rows:
        r["pred"] = canonicalize(r["pred"], labels)
    n = len(rows)
    correct = sum(r["pred"] == r["gold"] for r in rows)
    invalid = sum(r["pred"] not in label_set for r in rows)
    write_jsonl(pred_path, rows)
    return {"accuracy": correct / n, "invalid_rate": invalid / n}


def main() -> None:
    labels = json.loads(Path("data/labels.json").read_text())
    print(rescore_file(Path("results/lora_100_predictions.jsonl"), labels))


if __name__ == "__main__":
    main()
