# scripts/rescore.py
import json
import sys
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
    names = sys.argv[1:] or ["lora_10", "lora_25", "lora_50", "lora_100"]
    for name in names:
        pred_path = Path(f"results/{name}_predictions.jsonl")
        metrics = rescore_file(pred_path, labels)

        res_path = Path(f"results/{name}.json")
        res = json.loads(res_path.read_text())
        res.update(metrics)
        res_path.write_text(json.dumps(res, indent=2))
        print(name, metrics)


if __name__ == "__main__":
    main()
