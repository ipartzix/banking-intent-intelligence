# scripts/confusions.py
import json
from collections import Counter
from pathlib import Path

from banking_intent.data import read_jsonl

RUNS = {
    "LoRA-100": Path("results/lora_100_predictions.jsonl"),
    "Gemini": Path("results/gemini-3.5-flash-lite_predictions.jsonl"),
}


def top_confusions(rows: list[dict], k: int = 10) -> list[tuple[tuple[str, str], int]]:
    pairs = Counter((r["gold"], r["pred"]) for r in rows if r["gold"] != r["pred"])
    return pairs.most_common(k)


def examples_for(rows: list[dict], gold: str, pred: str, n: int = 2) -> list[str]:
    return [r["text"] for r in rows if r["gold"] == gold and r["pred"] == pred][:n]


def tag(pred: str, label_set: set[str]) -> str:
    return pred if pred in label_set else f"<invalid: {pred}>"


def report(name: str, rows: list[dict], label_set: set[str]) -> None:
    errors = sum(r["gold"] != r["pred"] for r in rows)
    invalid = sum(r["pred"] not in label_set for r in rows)
    print(f"\n{name}: {errors} errors out of {len(rows)} ({invalid} invalid labels)")
    top = top_confusions(rows)
    for (gold, pred), count in top:
        print(f"  {count}x  {gold}  ->  {tag(pred, label_set)}")
    for (gold, pred), _ in top[:3]:
        print(f"\n  examples: {gold} -> {pred}")
        for text in examples_for(rows, gold, pred):
            print(f"    - {text}")


def wrong_ids(rows: list[dict]) -> set[int]:
    return {r["id"] for r in rows if r["gold"] != r["pred"]}


def main() -> None:
    label_set = set(json.loads(Path("data/labels.json").read_text()))
    for name, path in RUNS.items():
        report(name, read_jsonl(path), label_set)

    # overlap: runs once, after both models are reported
    lora = {r["id"]: r for r in read_jsonl(RUNS["LoRA-100"])}
    gem = read_jsonl(RUNS["Gemini"])
    both = wrong_ids(list(lora.values())) & wrong_ids(gem)
    print(f"\nWrong for BOTH models: {len(both)}")
    for i in sorted(both):
        r = lora[i]
        print(f"  [{i}] gold={r['gold']} | lora={r['pred']} | text={r['text']}")


if __name__ == "__main__":
    main()
