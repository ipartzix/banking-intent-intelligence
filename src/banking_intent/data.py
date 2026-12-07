# src/banking_intent/data.py
#
# =====================================================
#  imports
# =====================================================
#

import json
from pathlib import Path
from urllib.request import urlretrieve

import pandas as pd

DEFAULT_RAW_DIR = Path("data/raw")
BASE_URL = (
    "https://github.com/PolyAI-LDN/task-specific-datasets/raw/master/banking_data"
)
FILES = ("train.csv", "test.csv")
EXPECTED_HEADER = "text,category"
EXPECTED_COLUMNS = ["text", "category"]


def ensure_data(raw_dir: Path = DEFAULT_RAW_DIR) -> dict[str, Path]:
    raw_dir.mkdir(parents=True, exist_ok=True)
    paths: dict[str, Path] = {}
    for name in FILES:
        target = raw_dir / name
        if target.exists() and target.stat().st_size > 0:
            print(f"found {target}")
        else:
            print(f"Downloading {name}")
            _download(f"{BASE_URL}/{name}", target)
        paths[Path(name).stem] = target
    return paths


# Private helper function doing the heavy lifting internally
def _download(url: str, target: Path) -> None:
    tmp = target.with_name(target.name + ".tmp")
    try:
        urlretrieve(url, tmp)
        with open(tmp, encoding="utf-8") as f:
            header = f.readline().strip()
        if header != EXPECTED_HEADER:
            raise ValueError(
                f"{url} did not return a CSV with header {EXPECTED_HEADER!r};"
                f"got {header[:60]!r}"
            )
        tmp.replace(target)
    finally:
        tmp.unlink(missing_ok=True)


def load_split(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    cols = list(df.columns)
    if cols != EXPECTED_COLUMNS:
        raise ValueError(f"unexpected columns: {cols}")
    nulls = int(df[EXPECTED_COLUMNS].isna().sum().sum())

    if nulls:
        raise ValueError(f"{nulls} null value in {path}")

    df["text"] = df["text"].str.strip()
    df["category"] = df["category"].str.strip()

    empty = len(df[df["text"] == ""])
    if empty:
        raise ValueError(f"{empty} empty texts in {path}")
    return df


def get_labels(train: pd.DataFrame, expected_count: int = 77) -> list[str]:
    labels = sorted(train["category"].unique())
    if len(labels) != expected_count:
        raise ValueError(f"expected {expected_count} labels, got {len(labels)}")
    return labels


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def read_jsonl(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]

OOS_LABEL = "out_of_scope"


def load_oos_lines(path: Path) -> list[str]:
    return [
        line.strip()
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]