import numpy as np
from pathlib import Path
from sklearn.model_selection import train_test_split

from banking_intent.constrained import ConstrainedClassifier
from banking_intent.data import ensure_data, get_labels, load_split, read_jsonl, write_jsonl
from banking_intent.train import VAL_SIZE

ADAPTER = "outputs/lora_100"
SEED = 42
TEST_PATH = Path("results/constrained_predictions.jsonl")   # 400 test rows with raw_logp
OOS_DEV = Path("results/oos_scores.jsonl")                  # 100 dev lines, already scored
OOS_TEST_IN = Path("data/oos_test.txt")


def main():
    paths = ensure_data()
    df = load_split(paths["train"])
    labels = get_labels(df)

    # identical to train.py, so these rows were never trained on
    _, val_idx = train_test_split(
        np.arange(len(df)), test_size=VAL_SIZE, stratify=df["category"], random_state=SEED
    )
    val_df = df.iloc[val_idx].reset_index(drop=True)
    print(f"validation rows: {len(val_df)}")

    clf = ConstrainedClassifier(ADAPTER, labels)

    val = []
    for t, c in zip(val_df["text"], val_df["category"]):
        o = {"text": t, "gold": c}
        o.update(clf.predict_full(t))
        val.append(o)
    write_jsonl(Path("results/val_scores.jsonl"), val)
    val_acc = np.mean([o["pred"] == o["gold"] for o in val])
    print(f"validation accuracy: {val_acc:.2%}")

    oos_test = []
    for line in OOS_TEST_IN.read_text(encoding="utf-8").splitlines():
        if line.strip():
            o = {"text": line.strip()}
            o.update(clf.predict_full(line.strip()))
            oos_test.append(o)
    write_jsonl(Path("results/oos_test_scores.jsonl"), oos_test)

    test = read_jsonl(TEST_PATH)
    oos_dev = read_jsonl(OOS_DEV)

    print("\nreject lowest X% of validation   tau    val_cov  test_cov  test_acc_answered  oos_dev_rej  oos_test_rej")
    for pct in [0, 2, 5, 8]:
        tau = float(np.percentile([o["raw_logp"] for o in val], pct)) if pct else min(o["raw_logp"] for o in val)
        vc = np.mean([o["raw_logp"] >= tau for o in val])
        kept = [o for o in test if o["raw_logp"] >= tau]
        tc = len(kept) / len(test)
        ta = np.mean([o["pred"] == o["gold"] for o in kept])
        rd = np.mean([o["raw_logp"] < tau for o in oos_dev])
        rt = np.mean([o["raw_logp"] < tau for o in oos_test])
        print(f"{pct:>28}%  {tau:8.2f}  {vc:7.1%}  {tc:8.1%}  {ta:16.1%}  {rd:10.1%}  {rt:11.1%}")

    tau = float(np.percentile([o["raw_logp"] for o in val], 5))
    print(f"\nchosen tau (5th percentile of validation) = {tau:.3f}")
    print("\nFresh off-topic lines that LEAK through (not rejected):")
    for o in sorted(oos_test, key=lambda o: -o["raw_logp"]):
        if o["raw_logp"] >= tau:
            print(f"{o['raw_logp']:7.2f}  {o['pred']:30s} {o['text'][:60]}")


if __name__ == "__main__":
    main()
