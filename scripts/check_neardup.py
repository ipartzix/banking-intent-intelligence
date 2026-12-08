import re
from difflib import SequenceMatcher
from pathlib import Path

D = Path("data")


def norm(s):
    s = re.sub(r"\s+", " ", s.lower().strip())
    return s.rstrip("?.! ").strip()


def read(name):
    return [norm(l) for l in (D / name).read_text(encoding="utf-8").splitlines() if l.strip()]


train = sorted(set(read("oos_train.txt")))

for test_name in ["oos_test.txt", "oos_test2.txt","oos_hard.txt"]:
    test = read(test_name)
    scored = []
    for t in test:
        best = max(train, key=lambda s: SequenceMatcher(None, t, s).ratio())
        scored.append((SequenceMatcher(None, t, best).ratio(), t, best))
    scored.sort(reverse=True)
    avg = sum(s for s, _, _ in scored) / len(scored)
    print(f"\n== {test_name}: mean best-match similarity {avg:.2f} ==")
    for s, t, b in scored[:5]:
        print(f"{s:.2f}\n  test : {t}\n  train: {b}")