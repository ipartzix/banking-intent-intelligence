from pathlib import Path

from banking_intent.constrained import ConstrainedClassifier
from banking_intent.data import ensure_data, get_labels, load_split, read_jsonl

ADAPTER = "outputs/lora_100"      # folder containing adapter_config.json
PRED_PATH = Path("results/lora_100_predictions.jsonl")
N = 20


def main():
    paths = ensure_data()
    print("data paths:", paths)
    labels = get_labels(load_split(paths["train"]))
    rows = read_jsonl(PRED_PATH)[:N]

    clf = ConstrainedClassifier(ADAPTER, labels)

    same = 0
    for r in rows:
        label, prob = clf.predict(r["text"])
        same += label == r["pred"]
        flag = "" if label == r["pred"] else "  <-- differs"
        print(f"{prob:.2f}  gold={r['gold']}  old={r['pred']}  new={label}{flag}")
        print(f"      {r['text'][:70]}")
    print(f"\nnew == old on {same}/{len(rows)}")


if __name__ == "__main__":
    main()
