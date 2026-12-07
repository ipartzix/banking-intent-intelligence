# src/banking_intent/error_analysis.py

import csv
import json
from collections import Counter
from pathlib import Path

PRED_PATH = Path("results/lora_100_predictions.jsonl")
OUT_PATH = Path("results/error_pairs.csv")


def main():
    rows = [
        json.loads(line)
        for line in PRED_PATH.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    wrong = [r for r in rows if r["gold"] != r["pred"]]
    acc = 1 - len(wrong) / len(rows)
    print(f"total={len(rows)} wrong={len(wrong)} accuracy={acc:.1%}")

    pairs = Counter((r["gold"], r["pred"]) for r in wrong)
    by_gold = Counter(r["gold"] for r in wrong)

    print("\nTop pairs (gold -> pred):")
    for (g, p), c in pairs.most_common(10):
        print(f"{c}  {g} -> {p}")

    print("\nIntents with the most errors:")
    for g, c in by_gold.most_common(10):
        print(f"{c}  {g}")

    with OUT_PATH.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["gold", "pred", "count"])
        for (g, p), c in pairs.most_common():
            w.writerow([g, p, c])


if __name__ == "__main__":
    main()