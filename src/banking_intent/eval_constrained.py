import time
from pathlib import Path

from banking_intent.constrained import ConstrainedClassifier
from banking_intent.data import ensure_data, get_labels, load_split, read_jsonl, write_jsonl

ADAPTER = "outputs/lora_100"
PRED_PATH = Path("results/lora_100_predictions.jsonl")
OUT_PATH = Path("results/constrained_predictions.jsonl")
OOS_IN = Path("data/oos.txt")
OOS_OUT = Path("results/oos_scores.jsonl")
SIGNALS = ["prob", "margin", "raw_logp"]


def auroc(pos, neg):
    wins = sum((p > n) + 0.5 * (p == n) for p in pos for n in neg)
    return wins / (len(pos) * len(neg))


def main():
    paths = ensure_data()
    labels = get_labels(load_split(paths["train"]))
    rows = read_jsonl(PRED_PATH)
    clf = ConstrainedClassifier(ADAPTER, labels)

    out, t0 = [], time.time()
    for i, r in enumerate(rows):
        o = {"id": r["id"], "text": r["text"], "gold": r["gold"]}
        o.update(clf.predict_full(r["text"]))
        out.append(o)
        if (i + 1) % 50 == 0:
            print(f"{i + 1}/{len(rows)}  {time.time() - t0:.0f}s")
    write_jsonl(OUT_PATH, out)

    oos = []
    for line in OOS_IN.read_text(encoding="utf-8").splitlines():
        if line.strip():
            o = {"text": line.strip()}
            o.update(clf.predict_full(line.strip()))
            oos.append(o)
    write_jsonl(OOS_OUT, oos)

    acc = sum(o["pred"] == o["gold"] for o in out) / len(out)
    print(f"\naccuracy = {acc:.2%}   in-domain n={len(out)}   off-topic n={len(oos)}")

    print("\nAUROC, in-domain vs off-topic (0.5 = useless, 1.0 = perfect):")
    for s in SIGNALS:
        print(f"  {s:9s} {auroc([o[s] for o in out], [o[s] for o in oos]):.3f}")

    print("\nthreshold on prob:   tau   coverage   acc_on_answered   oos_rejected")
    for tau in [0.5, 0.7, 0.8, 0.9, 0.95, 0.98]:
        kept = [o for o in out if o["prob"] >= tau]
        cov = len(kept) / len(out)
        a = sum(o["pred"] == o["gold"] for o in kept) / max(len(kept), 1)
        rej = sum(o["prob"] < tau for o in oos) / len(oos)
        print(f"                    {tau:.2f}   {cov:7.1%}   {a:14.1%}   {rej:11.1%}")


if __name__ == "__main__":
    main()
