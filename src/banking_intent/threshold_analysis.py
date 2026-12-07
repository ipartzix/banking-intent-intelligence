import json
from pathlib import Path


def load(p):
    return [json.loads(l) for l in Path(p).read_text(encoding="utf-8").splitlines() if l.strip()]


def main():
    ind = load("results/constrained_predictions.jsonl")
    oos = load("results/oos_scores.jsonl")
    vals = sorted(o["raw_logp"] for o in ind)

    print("reject lowest X% of in-domain  tau    coverage  acc_answered  oos_rejected")
    for pct in [0, 1, 2, 3, 5, 8, 10]:
        tau = vals[int(len(vals) * pct / 100)]
        kept = [o for o in ind if o["raw_logp"] >= tau]
        acc = sum(o["pred"] == o["gold"] for o in kept) / len(kept)
        rej = sum(o["raw_logp"] < tau for o in oos) / len(oos)
        print(f"{pct:>28}%  {tau:8.2f}  {len(kept) / len(ind):8.1%}  {acc:11.1%}  {rej:11.1%}")

    print("\nLowest-scoring in-domain messages (would be rejected first):")
    for o in sorted(ind, key=lambda o: o["raw_logp"])[:10]:
        print(f"{o['raw_logp']:7.2f}  gold={o['gold']}  pred={o['pred']}  {o['text'][:60]}")

    print("\nHighest-scoring off-topic messages (the ones that would leak through):")
    for o in sorted(oos, key=lambda o: -o["raw_logp"])[:10]:
        print(f"{o['raw_logp']:7.2f}  {o['pred']:30s} {o['text'][:60]}")


if __name__ == "__main__":
    main()
