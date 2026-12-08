import argparse  # CHANGED
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from banking_intent.constrained import ConstrainedClassifier
from banking_intent.data import (
    OOS_LABEL,
    ensure_data,
    get_labels,
    load_oos_lines,
    load_split,
    read_jsonl,
    write_jsonl,
)
from banking_intent.train import VAL_SIZE

ADAPTER = "outputs/lora_100_oos"
OOS_TRAIN = Path("data/oos_train.txt")
TEST_PATH = Path(
    "results/lora_100_predictions.jsonl"
)  # only for the 400 texts and gold labels
SEED = 42


def score(clf, texts):
    return [{"text": t, **clf.predict_full(t)} for t in texts]


def main():
    # CHANGED: --only lets you score a single set
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*", default=None)
    args = ap.parse_args()

    def want(name):  # CHANGED
        return args.only is None or name in args.only

    paths = ensure_data()
    df = load_split(paths["train"])
    labels = get_labels(df) + [OOS_LABEL]
    oos_df = pd.DataFrame({"text": load_oos_lines(OOS_TRAIN), "category": OOS_LABEL})
    df = pd.concat([df, oos_df], ignore_index=True)

    # identical to train.py, so these rows were never trained on
    _, val_idx = train_test_split(
        np.arange(len(df)),
        test_size=VAL_SIZE,
        stratify=df["category"],
        random_state=SEED,
    )
    val_df = df.iloc[val_idx].reset_index(drop=True)
    n_oos = (val_df["category"] == OOS_LABEL).sum()
    print(f"validation rows: {len(val_df)}  (out_of_scope among them: {n_oos})")

    clf = ConstrainedClassifier(ADAPTER, labels)

    # CHANGED: score val only if asked, otherwise reuse the saved scores
    if want("val"):
        val = score(clf, val_df["text"])
        for o, g in zip(val, val_df["category"]):
            o["gold"] = g
        write_jsonl(Path("results/v2_val_scores.jsonl"), val)
    else:
        val = read_jsonl(Path("results/v2_val_scores.jsonl"))

    ind = [o for o in val if o["gold"] != OOS_LABEL]
    oosv = [o for o in val if o["gold"] == OOS_LABEL]
    print(
        f"val accuracy in-domain: {np.mean([o['pred'] == o['gold'] for o in ind]):.2%}"
    )
    print(
        f"val out_of_scope recall: {np.mean([o['pred'] == OOS_LABEL for o in oosv]):.2%}"
    )

    tau = float(np.percentile([o["raw_logp"] for o in ind], 5))
    print(f"tau (5th percentile of in-domain validation raw_logp) = {tau:.3f}")

    def rejected(o):
        return o["pred"] == OOS_LABEL or o["raw_logp"] < tau

    # 400 test messages
    if want("test"):  # CHANGED
        rows = read_jsonl(TEST_PATH)
        test = score(clf, [r["text"] for r in rows])
        for o, r in zip(test, rows):
            o["gold"] = r["gold"]
        write_jsonl(Path("results/v2_test_scores.jsonl"), test)
        acc = np.mean([o["pred"] == o["gold"] for o in test])
        false_oos = np.mean([o["pred"] == OOS_LABEL for o in test])
        kept = [o for o in test if not rejected(o)]
        kept_acc = np.mean([o["pred"] == o["gold"] for o in kept])
        print(
            f"\nTEST (400): accuracy={acc:.2%}  predicted out_of_scope={false_oos:.2%}"
        )
        print(
            f"  with the reject rule: coverage={len(kept) / len(test):.1%}  accuracy on answered={kept_acc:.1%}"
        )

    # off-topic sets
    for name in ["oos_test", "oos_test2", "oos_hard"]:  # CHANGED: added oos_hard
        if not want(name):  # CHANGED
            continue
        p = Path(f"data/{name}.txt")
        if not p.exists():
            print(f"\n{name}: file not found, skipped")
            continue
        s = score(clf, load_oos_lines(p))
        write_jsonl(Path(f"results/v2_{name}_scores.jsonl"), s)
        as_oos = np.mean([o["pred"] == OOS_LABEL for o in s])
        by_rule = np.mean([rejected(o) for o in s])
        print(
            f"\n{name} (n={len(s)}): predicted out_of_scope={as_oos:.1%}  rejected by rule={by_rule:.1%}"
        )
        for o in sorted(s, key=lambda o: -o["raw_logp"]):
            if not rejected(o):
                print(
                    f"   leak  {o['raw_logp']:6.2f}  {o['pred']:28s} {o['text'][:55]}"
                )

    # new real banking messages: should NOT be rejected
    p = Path("data/inscope_new.txt")
    if want("inscope_new") and p.exists():  # CHANGED
        s = score(clf, load_oos_lines(p))
        write_jsonl(Path("results/v2_inscope_new_scores.jsonl"), s)
        wrong = np.mean([rejected(o) for o in s])
        print(f"\ninscope_new (n={len(s)}): wrongly rejected={wrong:.1%}")
        for o in s:
            tag = "REJECTED" if rejected(o) else "ok      "
            print(f"   {tag} {o['pred']:30s} {o['text'][:55]}")


if __name__ == "__main__":
    main()