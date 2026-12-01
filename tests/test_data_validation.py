import csv
from pathlib import Path

from banking_intent.data.validation import validate_dataset


def make_rows(prefix: str, category_count: int = 77) -> list[dict[str, str]]:
    """Create synthetic dataset rows with unique messages and categories."""
    return [
        {
            "text": f"{prefix} customer message {index}",
            "category": f"intent_{index}",
        }
        for index in range(category_count)
    ]


def write_csv(path: Path, rows: list[dict[str, str]]) -> None:
    """Write synthetic rows to a CSV file."""
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=["text", "category"])
        writer.writeheader()
        writer.writerows(rows)


def get_check(report, name: str):
    """Return a validation check by its name."""
    return next(check for check in report.checks if check.name == name)


def test_valid_datasets_pass_validation(tmp_path: Path) -> None:
    train_path = tmp_path / "train.csv"
    test_path = tmp_path / "test.csv"

    write_csv(train_path, make_rows("train"))
    write_csv(test_path, make_rows("test"))

    report = validate_dataset(train_path, test_path)

    assert report.is_valid
    assert report.failed_count == 0
    assert report.warning_count == 0


def test_missing_required_column_fails_schema_validation(
    tmp_path: Path,
) -> None:
    train_path = tmp_path / "train.csv"
    test_path = tmp_path / "test.csv"

    with train_path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=["text"])
        writer.writeheader()
        writer.writerow({"text": "Where is my payment?"})

    write_csv(test_path, make_rows("test"))

    report = validate_dataset(train_path, test_path)

    schema_check = get_check(report, "train.csv: schema")

    assert not schema_check.passed
    assert "category" in schema_check.message
    assert not report.is_valid


def test_missing_text_and_category_values_are_detected(
    tmp_path: Path,
) -> None:
    train_path = tmp_path / "train.csv"
    test_path = tmp_path / "test.csv"

    train_rows = make_rows("train")
    train_rows[0]["text"] = ""
    train_rows[1]["category"] = ""

    write_csv(train_path, train_rows)
    write_csv(test_path, make_rows("test"))

    report = validate_dataset(train_path, test_path)

    text_check = get_check(report, "train.csv: missing text")
    category_check = get_check(report, "train.csv: missing category")

    assert not text_check.passed
    assert "Found 1" in text_check.message

    assert not category_check.passed
    assert "Found 1" in category_check.message


def test_duplicate_rows_and_messages_are_detected(
    tmp_path: Path,
) -> None:
    train_path = tmp_path / "train.csv"
    test_path = tmp_path / "test.csv"

    train_rows = make_rows("train")
    train_rows.append(train_rows[0].copy())

    write_csv(train_path, train_rows)
    write_csv(test_path, make_rows("test"))

    report = validate_dataset(train_path, test_path)

    duplicate_rows_check = get_check(
        report,
        "train.csv: duplicate rows",
    )
    duplicate_messages_check = get_check(
        report,
        "train.csv: duplicate messages",
    )

    assert not duplicate_rows_check.passed
    assert "Found 1" in duplicate_rows_check.message

    assert not duplicate_messages_check.passed
    assert "Found 1" in duplicate_messages_check.message


def test_incorrect_category_count_is_detected(
    tmp_path: Path,
) -> None:
    train_path = tmp_path / "train.csv"
    test_path = tmp_path / "test.csv"

    write_csv(train_path, make_rows("train", category_count=76))
    write_csv(test_path, make_rows("test"))

    report = validate_dataset(train_path, test_path)

    category_check = get_check(report, "train.csv: category count")

    assert not category_check.passed
    assert "Found 76 categories" in category_check.message


def test_train_test_category_mismatch_is_detected(
    tmp_path: Path,
) -> None:
    train_path = tmp_path / "train.csv"
    test_path = tmp_path / "test.csv"

    train_rows = make_rows("train")
    test_rows = make_rows("test")

    test_rows[-1]["category"] = "intent_extra"

    write_csv(train_path, train_rows)
    write_csv(test_path, test_rows)

    report = validate_dataset(train_path, test_path)

    consistency_check = get_check(
        report,
        "Train/test category consistency",
    )

    assert not consistency_check.passed
    assert "intent_extra" in consistency_check.message


def test_train_test_message_overlap_is_detected(
    tmp_path: Path,
) -> None:
    train_path = tmp_path / "train.csv"
    test_path = tmp_path / "test.csv"

    train_rows = make_rows("train")
    test_rows = make_rows("test")

    test_rows[0]["text"] = train_rows[0]["text"]

    write_csv(train_path, train_rows)
    write_csv(test_path, test_rows)

    report = validate_dataset(train_path, test_path)

    overlap_check = get_check(
        report,
        "Train/test exact text overlap",
    )

    assert not overlap_check.passed
    assert "Found 1 overlapping messages" in overlap_check.message


def test_missing_train_file_fails_readability_check(
    tmp_path: Path,
) -> None:
    train_path = tmp_path / "missing_train.csv"
    test_path = tmp_path / "test.csv"

    write_csv(test_path, make_rows("test"))

    report = validate_dataset(train_path, test_path)

    readability_check = get_check(report, "Train CSV readability")

    assert not readability_check.passed
    assert "Dataset not found" in readability_check.message
    assert not report.is_valid


def test_csv_without_header_fails_readability_check(
    tmp_path: Path,
) -> None:
    train_path = tmp_path / "train.csv"
    test_path = tmp_path / "test.csv"

    train_path.write_text("", encoding="utf-8")
    write_csv(test_path, make_rows("test"))

    report = validate_dataset(train_path, test_path)

    readability_check = get_check(report, "Train CSV readability")

    assert not readability_check.passed
    assert "CSV has no header" in readability_check.message
