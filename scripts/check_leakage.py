import json
import re
from pathlib import Path

import pandas as pd

D = Path("data")


def normalize(s: str) -> str:
    s = s.lower().strip()
    s = re.sub(r"\s+", " ", s)
    return s.rstrip("?.! ").strip()


def read_txt(name):
    lines = (D / name).read_text(encoding="utf-8").splitlines()
    return [normalize(l) for l in lines if l.strip()]


def read_test_400():
    with open(D / "test_400.jsonl", encoding="utf-8") as f:
        return [normalize(json.loads(l)["text"]) for l in f if l.strip()]


def read_train_csv():
    df = pd.read_csv(D / "raw" / "train.csv")
    col = "text" if "text" in df.columns else df.columns[0]
    return [normalize(str(t)) for t in df[col]]


sources = {
    "oos_train": read_txt("oos_train.txt"),
    "oos_test": read_txt("oos_test.txt"),
    "oos_test2": read_txt("oos_test2.txt"),
    "oos_hard": read_txt("oos_hard.txt"),
    "inscope_new": read_txt("inscope_new.txt"),
    "test_400": read_test_400(),
    "raw_train": read_train_csv(),
}

print("== sizes and internal duplicates ==")
for name, rows in sources.items():
    print(f"{name:12s} rows={len(rows):5d} unique={len(set(rows)):5d} "
          f"dupes={len(rows) - len(set(rows))}")

pairs = [
    ("oos_train", "oos_test"),
    ("oos_train", "oos_test2"),
    ("oos_train", "oos_hard"),
    ("oos_test", "oos_test2"),
    ("oos_test", "oos_hard"),
    ("oos_test2", "oos_hard"),
    ("oos_train", "test_400"),
    ("oos_test", "test_400"),
    ("oos_test2", "test_400"),
    ("oos_hard", "test_400"),
    ("inscope_new", "test_400"),
    ("inscope_new", "raw_train"),
    ("oos_test", "raw_train"),
    ("oos_test2", "raw_train"),
    ("oos_hard", "raw_train"),
]

print("\n== cross-set overlaps (all should be 0) ==")
bad = 0
for a, b in pairs:
    inter = set(sources[a]) & set(sources[b])
    flag = "OK " if not inter else "BAD"
    print(f"[{flag}] {a} ∩ {b}: {len(inter)}")
    for s in sorted(inter)[:10]:
        print("       ", s)
    bad += len(inter)

print("\nTOTAL OVERLAPS:", bad)