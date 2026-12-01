"""Read-only validation utilities for the Banking77 dataset."""

from __future__ import annotations

import argparse
import csv
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

EXPECTED_COLUMNS = {"text", "category"}
EXPECTED_CATEGORY_COUNT = 77


@dataclass
class CheckResult:
    """Represents the result of one validation check."""

    name: str
    passed: bool
    message: str
    severity: str = "error"


@dataclass
class DatasetInfo:
    """Stores information extracted from a CSV dataset."""

    path: Path
    rows: list[dict[str, str]]
    columns: list[str]
    category_counts: Counter[str] = field(default_factory=Counter)


@dataclass
class ValidationReport:
    """Collects validation results."""

    checks: list[CheckResult] = field(default_factory=list)

    def add(
        self,
        name: str,
        passed: bool,
        message: str,
        severity: str = "error",
    ) -> None:
        self.checks.append(CheckResult(name, passed, message, severity))

    @property
    def passed_count(self) -> int:
        return sum(check.passed for check in self.checks)

    @property
    def failed_count(self) -> int:
        return sum(
            not check.passed and check.severity == "error" for check in self.checks
        )

    @property
    def warning_count(self) -> int:
        return sum(
            not check.passed and check.severity == "warning" for check in self.checks
        )

    @property
    def is_valid(self) -> bool:
        return self.failed_count == 0


def load_csv(path: Path) -> DatasetInfo:
    """Read a CSV file without modifying it.

    Raises:
        FileNotFoundError: If the CSV does not exist.
        ValueError: If the CSV is empty or has no header.
        csv.Error: If CSV parsing fails.
    """
    if not path.is_file():
        raise FileNotFoundError(f"Dataset not found: {path}")

    with path.open("r", encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)

        if not reader.fieldnames:
            raise ValueError(f"CSV has no header: {path}")

        columns = reader.fieldnames
        rows = list(reader)

    return DatasetInfo(
        path=path,
        rows=rows,
        columns=columns,
        category_counts=Counter(
            row["category"] for row in rows if row.get("category") is not None
        ),
    )


def validate_schema(
    dataset: DatasetInfo,
    report: ValidationReport,
) -> None:
    """Check that required columns are present."""
    missing_columns = EXPECTED_COLUMNS - set(dataset.columns)

    report.add(
        name=f"{dataset.path.name}: schema",
        passed=not missing_columns,
        message=(
            "Required columns are present."
            if not missing_columns
            else f"Missing columns: {sorted(missing_columns)}"
        ),
    )


def validate_missing_values(
    dataset: DatasetInfo,
    report: ValidationReport,
) -> None:
    """Check for empty text and category values."""
    if not EXPECTED_COLUMNS.issubset(dataset.columns):
        return

    missing_text = sum(not (row.get("text") or "").strip() for row in dataset.rows)

    missing_category = sum(
        not (row.get("category") or "").strip() for row in dataset.rows
    )

    report.add(
        name=f"{dataset.path.name}: missing text",
        passed=missing_text == 0,
        message=f"Found {missing_text} empty text values.",
    )

    report.add(
        name=f"{dataset.path.name}: missing category",
        passed=missing_category == 0,
        message=f"Found {missing_category} empty category values.",
    )


def validate_duplicates(
    dataset: DatasetInfo,
    report: ValidationReport,
) -> None:
    """Check duplicate rows and duplicate messages."""
    if not EXPECTED_COLUMNS.issubset(dataset.columns):
        return

    full_rows = [
        tuple(row.get(column) for column in dataset.columns) for row in dataset.rows
    ]

    duplicate_rows = len(full_rows) - len(set(full_rows))

    texts = [row.get("text", "") for row in dataset.rows]
    duplicate_texts = len(texts) - len(set(texts))

    report.add(
        name=f"{dataset.path.name}: duplicate rows",
        passed=duplicate_rows == 0,
        message=f"Found {duplicate_rows} duplicate rows.",
    )

    report.add(
        name=f"{dataset.path.name}: duplicate messages",
        passed=duplicate_texts == 0,
        message=f"Found {duplicate_texts} duplicate messages.",
    )


def validate_categories(
    dataset: DatasetInfo,
    report: ValidationReport,
) -> None:
    """Check category count and report unusual label formatting.

    Original labels are never changed.
    """
    if "category" not in dataset.columns:
        return

    category_count = len(dataset.category_counts)

    report.add(
        name=f"{dataset.path.name}: category count",
        passed=category_count == EXPECTED_CATEGORY_COUNT,
        message=(
            f"Found {category_count} categories; expected {EXPECTED_CATEGORY_COUNT}."
        ),
    )

    unusual_labels = [
        label
        for label in dataset.category_counts
        if (
            label != label.strip()
            or not label.islower()
            or not all(character.isalnum() or character == "_" for character in label)
        )
    ]

    report.add(
        name=f"{dataset.path.name}: label formatting",
        passed=not unusual_labels,
        message=(
            "All labels follow the expected formatting convention."
            if not unusual_labels
            else f"Unusual labels (preserved): {unusual_labels}"
        ),
        severity="warning",
    )


def validate_split_consistency(
    train: DatasetInfo,
    test: DatasetInfo,
    report: ValidationReport,
) -> None:
    """Check train/test category consistency and exact text overlap."""
    if not EXPECTED_COLUMNS.issubset(train.columns):
        return

    if not EXPECTED_COLUMNS.issubset(test.columns):
        return

    train_categories = set(train.category_counts)
    test_categories = set(test.category_counts)

    report.add(
        name="Train/test category consistency",
        passed=train_categories == test_categories,
        message=(
            "Both splits contain the same categories."
            if train_categories == test_categories
            else (
                f"Train-only: {sorted(train_categories - test_categories)}; "
                f"Test-only: {sorted(test_categories - train_categories)}"
            )
        ),
    )

    train_texts = {row["text"] for row in train.rows if row.get("text") is not None}

    test_texts = {row["text"] for row in test.rows if row.get("text") is not None}

    overlap = train_texts & test_texts

    report.add(
        name="Train/test exact text overlap",
        passed=not overlap,
        message=f"Found {len(overlap)} overlapping messages.",
    )


def validate_dataset(
    train_path: Path,
    test_path: Path,
) -> ValidationReport:
    """Run all read-only Banking77 validation checks."""
    report = ValidationReport()

    try:
        train = load_csv(train_path)
        report.add(
            "Train CSV readability",
            True,
            f"Successfully read {len(train.rows)} rows.",
        )
    except (OSError, UnicodeError, csv.Error, ValueError) as error:
        report.add("Train CSV readability", False, str(error))
        return report

    try:
        test = load_csv(test_path)
        report.add(
            "Test CSV readability",
            True,
            f"Successfully read {len(test.rows)} rows.",
        )
    except (OSError, UnicodeError, csv.Error, ValueError) as error:
        report.add("Test CSV readability", False, str(error))
        return report

    if not train.rows:
        report.add("Train dataset non-empty", False, "Train dataset is empty.")
    else:
        report.add("Train dataset non-empty", True, "Train dataset is non-empty.")

    if not test.rows:
        report.add("Test dataset non-empty", False, "Test dataset is empty.")
    else:
        report.add("Test dataset non-empty", True, "Test dataset is non-empty.")

    validate_schema(train, report)
    validate_schema(test, report)

    validate_missing_values(train, report)
    validate_missing_values(test, report)

    validate_duplicates(train, report)
    validate_duplicates(test, report)

    validate_categories(train, report)
    validate_categories(test, report)

    validate_split_consistency(train, test, report)

    return report


def print_report(report: ValidationReport) -> None:
    """Display validation results in the terminal."""
    print("\n" + "=" * 60)
    print("BANKING77 DATASET VALIDATION")
    print("=" * 60)

    for check in report.checks:
        if check.passed:
            status = "PASS"
        elif check.severity == "warning":
            status = "WARN"
        else:
            status = "FAIL"

        print(f"[{status}] {check.name}")
        print(f"       {check.message}")

    print("\n" + "=" * 60)
    print("VALIDATION SUMMARY")
    print("=" * 60)

    print(f"Checks passed: {report.passed_count}")
    print(f"Checks failed: {report.failed_count}")
    print(f"Warnings:      {report.warning_count}")

    if report.is_valid:
        print("\nDataset passed all critical validation checks.")
    else:
        print("\nDataset validation failed. Review the errors.")

    print("=" * 60)


def main() -> int:
    """CLI entry point."""
    parser = argparse.ArgumentParser(
        description="Validate the Banking77 train and test CSV files."
    )

    parser.add_argument(
        "--train",
        type=Path,
        default=Path("data/raw/train.csv"),
        help="Path to the training CSV.",
    )

    parser.add_argument(
        "--test",
        type=Path,
        default=Path("data/raw/test.csv"),
        help="Path to the testing CSV.",
    )

    args = parser.parse_args()

    report = validate_dataset(args.train, args.test)
    print_report(report)

    return 0 if report.is_valid else 1


if __name__ == "__main__":
    raise SystemExit(main())
