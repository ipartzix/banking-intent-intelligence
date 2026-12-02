# =====================================================
#  imports
# =====================================================
from pathlib import Path
from urllib.request import urlretrieve

DEFAULT_RAW_DIR = Path("data/raw")
BASE_URL = (
    "https://github.com/PolyAI-LDN/task-specific-datasets/raw/master/banking_data"
)
FILES = ("train.csv", "test.csv")
EXPECTED_HEADER = "text,category"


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
