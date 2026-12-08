import json
import math
import re
import numpy as np
from difflib import SequenceMatcher
from pathlib import Path

R = Path("results")
D = Path("data")
OOS = "out_of_scope"
SIM_CUTOFF = 0.7


def norm(s):
    s = re.sub(r"\s+", " ", s.lower().strip())
    return s.rstrip("?.! ").strip()


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def wilson(k, n, z=1.96):
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    denom = 1 + z**2 / n
    centre = (p + z**2 / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / denom
    return (round(centre - half, 4), round(centre + half, 4))


def rate(k, n):
    lo, hi = wilson(k, n)
    return {"k": k, "n": n, "rate": round(k / n, 4) if n else None, "ci95": [lo, hi]}


# ---- in-scope test set (the fixed 400) ----
test = read_jsonl(R / "v2_test_scores.jsonl")
n = len(test)
correct = sum(r["pred"] == r["gold"] for r in test)
false_reject = sum(r["pred"] == OOS for r in test)

summary = {
    "inscope_test": {
        "accuracy": rate(correct, n),
        "false_reject_rate": rate(false_reject, n),
    }
}

# regression check against v1 if its result file exists
v1_path = R / "lora_100.json"
if v1_path.exists():
    v1_acc = json.load(open(v1_path))["accuracy"]
    summary["inscope_test"]["v1_accuracy"] = v1_acc
    summary["inscope_test"]["delta_vs_v1_points"] = round((correct / n - v1_acc) * 100, 2)

# ---- OOS sets: recall, plus recall on the low-similarity subset ----
oos_train = sorted({norm(l) for l in (D / "oos_train.txt").read_text(encoding="utf-8").splitlines() if l.strip()})


def max_sim(text):
    t = norm(text)
    return max(SequenceMatcher(None, t, s).ratio() for s in oos_train)


oos_files = {
    "oos_test": "v2_oos_test_scores.jsonl",
    "oos_test2": "v2_oos_test2_scores.jsonl",
    "oos_hard": "v2_oos_hard_scores.jsonl",   # skipped if the file does not exist yet
}

summary["oos"] = {}
for name, fname in oos_files.items():
    path = R / fname
    if not path.exists():
        continue
    rows = read_jsonl(path)
    sims = [max_sim(r["text"]) for r in rows]
    hit = [r["pred"] == OOS for r in rows]
    low = [h for h, s in zip(hit, sims) if s < SIM_CUTOFF]
    summary["oos"][name] = {
        "recall_all": rate(sum(hit), len(hit)),
        f"recall_sim_below_{SIM_CUTOFF}": rate(sum(low), len(low)),
        "mean_sim_to_oos_train": round(sum(sims) / len(sims), 3),
    }

# ---- new in-scope messages (small, qualitative) ----
p = R / "v2_inscope_new_scores.jsonl"
if p.exists():
    rows = read_jsonl(p)
    if rows and "gold" in rows[0]:
        summary["inscope_new"] = {
            "accuracy": rate(sum(r["pred"] == r["gold"] for r in rows), len(rows)),
            "note": "qualitative only, too small to quote as a headline",
        }

# ---- tau rule (label OR low confidence), threshold from validation only ----
val = read_jsonl(R / "v2_val_scores.jsonl")
ind_logp = [r["raw_logp"] for r in val if r["gold"] != OOS]
tau = float(np.percentile(ind_logp, 5))


def rejected(r):
    return r["pred"] == OOS or r["raw_logp"] < tau


kept = [r for r in test if not rejected(r)]
summary["tau_rule"] = {
    "tau": round(tau, 3),
    "false_reject_rate": rate(n - len(kept), n),
    "coverage": rate(len(kept), n),
    "accuracy_on_answered": rate(
        sum(r["pred"] == r["gold"] for r in kept), len(kept)
    ),
    "oos_recall": {},
}
for name, fname in oos_files.items():
    path = R / fname
    if not path.exists():
        continue
    rows = read_jsonl(path)
    summary["tau_rule"]["oos_recall"][name] = rate(
        sum(rejected(r) for r in rows), len(rows)
    )

json.dump(summary, open(R / "v2_summary.json", "w"), indent=2)
print(json.dumps(summary, indent=2))