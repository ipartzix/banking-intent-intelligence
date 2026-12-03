# src/banking_intent/testset.py

import json
import logging
import random
from collections import Counter
from pathlib import Path

from banking_intent.data import DEFAULT_RAW_DIR, get_labels, load_split, write_jsonl

logger = logging.getLogger(__name__)

SEED = 42
N = 400


def make_testset(
    raw_dir: Path = DEFAULT_RAW_DIR,
    out_dir: Path = Path("data"),
    seed: int = SEED,
    n: int = N,
) -> None:
    train = load_split(raw_dir / "train.csv")
    test = load_split(raw_dir / "test.csv")
    labels = get_labels(train)

    pool = test[~test["text"].isin(train["text"])]
    logger.info("dropped %d leaked test rows", len(test) - len(pool))

    chosen = random.Random(seed).sample(pool.index.tolist(), n)

    rows = [
        {"id": i, "text": test.loc[i, "text"], "label": test.loc[i, "category"]}
        for i in chosen
    ]
    write_jsonl(out_dir / "test_400.jsonl", rows)
    with open(out_dir / "labels.json", "w", encoding="utf-8") as f:
        json.dump(labels, f, indent=2)

    counter = Counter(row["label"] for row in rows)
    logger.info("pool=%d, labels covered=%d/%d", len(pool), len(counter), len(labels))
    thin = sum(1 for c in counter.values() if c < 3)
    logger.info("labels with <3 examples: %d", thin)
