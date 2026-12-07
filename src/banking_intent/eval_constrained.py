import time
from pathlib import Path

from banking_intent.constrained import ConstrainedClassifier
from banking_intent.data import ensure_data, get_labels, load_split, read_jsonl, write_jsonl

ADAPTER = "outputs/lora_100"
PRED_PATH = Path("results/lora_100_predictions.jsonl")
OUT_PATH = Path("results/constrained_predictions.jsonl")
OOS_PATH = Path("data/oos.txt")          # one off-topic message per line


def main():
    paths = ensure_data()
    labels = get_labels(load_split(paths["train"]))
    rows = read_jsonl(PRED_PATH)
    clf = ConstrainedClassifier(ADAPTER, labels)

    out, t0 = [], time.time()
    for i, r in enumerate(rows):
        label, prob = clf.predict(r["text"])
        out.append({"id": r["id"], "text": r["text"], "gold": r["gold"],
                    "pred": label, "prob": round(prob, 4)})
        if (i + 1) % 50 == 0:
            print(f"{i + 1}/{len(rows)}  {time.time() - t0:.0f}s")
    write_jsonl(OUT_PATH, out)

    right = [o["prob"] for o in out if o["pred"] == o["gold"]]
    wrong = [o["prob"] for o in out if o["pred"] != o["gold"]]
    print(f"\naccuracy = {len(right) / len(out):.2%}  (wrong = {len(wrong)})")
    print(f"mean prob  correct = {sum(right) / len(right):.3f}")
    print(f"mean prob  wrong   = {sum(wrong) / len(wrong):.3f}")

    if OOS_PATH.exists():
        print("\nOff-topic messages:")
        for line in OOS_PATH.read_text(encoding="utf-8").splitlines():
            if line.strip():
                label, prob = clf.predict(line.strip())
                print(f"{prob:.2f}  {label:35s} {line.strip()}")


if __name__ == "__main__":
    main()
