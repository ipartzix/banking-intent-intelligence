"""Tests for Banking77 class distribution analysis."""

from collections import Counter
from pathlib import Path

import pytest

from banking_intent.data.distribution import analyze_class_distribution
from banking_intent.data.validation import DatasetInfo


def make_dataset(category_counts: Counter[str]) -> DatasetInfo:
    """Create a minimal dataset for distribution tests."""
    return DatasetInfo(
        path=Path("test.csv"),
        rows=[],
        columns=["text", "category"],
        category_counts=category_counts,
    )


def test_distribution_calculates_correct_statistics() -> None:
    dataset = make_dataset(
        Counter(
            {
                "cash_withdrawal": 3,
                "cash_deposit": 2,
                "cash_not_received": 1,
            }
        )
    )

    result = analyze_class_distribution(dataset)

    assert result.total_messages == 6
    assert result.total_classes == 3
    assert result.min_count == 1
    assert result.max_count == 3
    assert result.mean_count == 2.0
    assert result.median_count == 2
    assert result.imbalance_ratio == 3.0


def test_distribution_sorts_class_labels() -> None:
    dataset = make_dataset(
        Counter(
            {
                "zebra": 2,
                "apple": 3,
                "mango": 1,
            }
        )
    )

    result = analyze_class_distribution(dataset)

    assert list(result.class_counts) == ["apple", "mango", "zebra"]


def test_distribution_rejects_empty_categories() -> None:
    dataset = make_dataset(Counter())

    with pytest.raises(ValueError, match="no categories found"):
        analyze_class_distribution(dataset)


def test_distribution_rejects_non_positive_counts() -> None:
    dataset = make_dataset(Counter({"cash_withdrawal": 0}))

    with pytest.raises(ValueError, match="must all be positive"):
        analyze_class_distribution(dataset)
