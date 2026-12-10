import csv, json, os, statistics, sys, time

import torch

sys.path.insert(0, "app")
from app import predict            # loads the model on CPU, same code path as the demo

rows = [json.loads(l) for l in open("data/test_400.jsonl", encoding="utf-8")][:40]

predict("warm up message")          # first call is slow, so don't count it

records, correct = [], 0
for r in rows:
    t = time.perf_counter()
    label, prob = predict(r["text"])
    dt = time.perf_counter() - t
    ok = label == r["label"]
    correct += ok
    records.append({"id": r["id"], "text": r["text"], "gold": r["label"],
                    "pred": label, "prob": round(prob, 4),
                    "correct": ok, "latency_s": round(dt, 4)})

times = sorted(x["latency_s"] for x in records)
n = len(times)
summary = (
    f"threads={torch.get_num_threads()}  cpu_count={os.cpu_count()}\n"
    f"n={n}  mean={statistics.mean(times):.2f}s  "
    f"median={statistics.median(times):.2f}s  p95={times[int(n * 0.95) - 1]:.2f}s\n"
    f"accuracy on these {n}: {correct / n:.1%}\n"
)
print(summary)

os.makedirs("results", exist_ok=True)
with open("results/latency_bench.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=list(records[0].keys()))
    w.writeheader()
    w.writerows(records)
with open("results/latency_summary.txt", "w", encoding="utf-8") as f:
    f.write(summary)