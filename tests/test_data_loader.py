import csv
from pathlib import Path

import pytest

from banking_intent.data.loader import load_banking77_dataset


def write_csv(path: Path, rows: list[dict[str, str]]) -> None:
    """Write test dataset rows to a CSV file."""
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=["text", "category"])
        writer.writeheader()
        writer.writerows(rows)


def make_rows(prefix: str) -> list[dict[str, str]]:
    """Create representative dataset rows."""
    return [
        {"text": f"{prefix} message {index}", "category": f"intent_{index}"}
        for index in range(3)
    ]


def test_load_banking77_dataset_returns_both_splits(
    tmp_path: Path,
) -> None:
    train_path = tmp_path / "train.csv"
    test_path = tmp_path / "test.csv"

    write_csv(train_path, make_rows("train"))
    write_csv(test_path, make_rows("test"))

    dataset = load_banking77_dataset(train_path, test_path)

    assert len(dataset.train.rows) == 3
    assert len(dataset.test.rows) == 3

    assert dataset.train.columns == ["text", "category"]
    assert dataset.test.columns == ["text", "category"]

    assert dataset.train.rows[0]["text"] == "train message 0"
    assert dataset.test.rows[0]["text"] == "test message 0"

    assert dataset.train.category_counts["intent_0"] == 1
    assert dataset.test.category_counts["intent_0"] == 1


@pytest.mark.parametrize("missing_split", ["train", "test"])
def test_missing_dataset_file_raises_error(
    tmp_path: Path,
    missing_split: str,
) -> None:
    train_path = tmp_path / "train.csv"
    test_path = tmp_path / "test.csv"

    if missing_split != "train":
        write_csv(train_path, make_rows("train"))

    if missing_split != "test":
        write_csv(test_path, make_rows("test"))

    with pytest.raises(FileNotFoundError, match="Dataset not found"):
        load_banking77_dataset(train_path, test_path)


def test_loader_does_not_modify_source_files(tmp_path: Path) -> None:
    train_path = tmp_path / "train.csv"
    test_path = tmp_path / "test.csv"

    write_csv(train_path, make_rows("train"))
    write_csv(test_path, make_rows("test"))

    original_train = train_path.read_bytes()
    original_test = test_path.read_bytes()

    load_banking77_dataset(train_path, test_path)

    assert train_path.read_bytes() == original_train
    assert test_path.read_bytes() == original_test
