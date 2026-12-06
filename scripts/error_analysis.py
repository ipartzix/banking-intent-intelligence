# scripts/error_analysis.py

import json
from collections import Counter
from math import comb
from pathlib import Path

RESULTS = Path(__file__).resolve().parent.parent / "results"


def read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def load_preds(path: Path) -> dict[int, dict]:
    rows = read_jsonl(path)
    preds = {r["id"]: r for r in rows}
    assert len(preds) == len(rows), f"duplicate ids in {path.name}"
    return preds


def top_confusions(preds: dict, k: int = 10) -> list:
    wrong = Counter(
        (r["gold"], r["pred"]) for r in preds.values() if r["pred"] != r["gold"]
    )
    return wrong.most_common(k)


def count_invalid(preds: dict, labels: set[str]) -> int:
    return sum(1 for r in preds.values() if r["pred"] not in labels)


def mcnemar_exact(a: dict, b: dict) -> dict:
    assert a.keys() == b.keys()
    only_a = only_b = 0
    for i in a:
        a_ok = a[i]["pred"] == a[i]["gold"]
        b_ok = b[i]["pred"] == b[i]["gold"]
        if a_ok and not b_ok:
            only_a += 1
        elif b_ok and not a_ok:
            only_b += 1
    n = only_a + only_b
    m = min(only_a, only_b)
    p = min(1.0, 2 * sum(comb(n, i) for i in range(m + 1)) / 2**n) if n else 1.0
    return {"only_a": only_a, "only_b": only_b, "p": p}


def main() -> None:
    lora = load_preds(RESULTS / "lora_100_predictions.jsonl")
    gem = load_preds(RESULTS / "gemini-3.5-flash-lite_predictions.jsonl")
    assert lora.keys() == gem.keys()
    labels = set(json.loads((RESULTS.parent / "data" / "labels.json").read_text()))

    for name, preds in [("LoRA 100%", lora), ("Gemini", gem)]:
        wrong = sum(r["pred"] != r["gold"] for r in preds.values())
        print(f"\n{name}: {wrong} wrong, {count_invalid(preds, labels)} invalid")
        for (gold, pred), n in top_confusions(preds):
            print(f"  {n}x  {gold} -> {pred}")


if __name__ == "__main__":
    main()
