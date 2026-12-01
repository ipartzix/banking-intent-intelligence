"""Tests for reproducible Banking77 dataset splitting."""

from collections import Counter
from pathlib import Path

import pytest

from banking_intent.data.splitting import (
    stratified_train_validation_split,
)
from banking_intent.data.validation import DatasetInfo


def make_dataset(
    category_counts: dict[str, int],
) -> DatasetInfo:
    """Create a synthetic dataset with the requested category counts."""
    rows = []

    for category, count in category_counts.items():
        for index in range(count):
            rows.append(
                {
                    "text": f"{category} customer message {index}",
                    "category": category,
                }
            )

    return DatasetInfo(
        path=Path("train.csv"),
        rows=rows,
        columns=["text", "category"],
        category_counts=Counter(row["category"] for row in rows),
    )


def test_split_uses_expected_validation_size() -> None:
    dataset = make_dataset(
        {
            "cash_withdrawal": 35,
            "cash_deposit": 41,
            "cash_not_received": 9927,
        }
    )

    result = stratified_train_validation_split(dataset)

    assert len(result.validation.rows) == 1001
    assert len(result.train.rows) == 9002


def test_split_is_reproducible() -> None:
    dataset = make_dataset(
        {
            "cash_withdrawal": 100,
            "cash_deposit": 100,
            "cash_not_received": 100,
        }
    )

    first = stratified_train_validation_split(dataset)
    second = stratified_train_validation_split(dataset)

    assert first.train.rows == second.train.rows
    assert first.validation.rows == second.validation.rows


def test_split_preserves_every_category() -> None:
    dataset = make_dataset(
        {
            "cash_withdrawal": 100,
            "cash_deposit": 100,
            "cash_not_received": 100,
        }
    )

    result = stratified_train_validation_split(dataset)

    expected_categories = set(dataset.category_counts)

    assert set(result.train.category_counts) == expected_categories
    assert set(result.validation.category_counts) == expected_categories


def test_split_preserves_class_proportions() -> None:
    dataset = make_dataset(
        {
            "cash_withdrawal": 100,
            "cash_deposit": 200,
            "cash_not_received": 300,
        }
    )

    result = stratified_train_validation_split(dataset)

    assert result.validation.category_counts == {
        "cash_withdrawal": 10,
        "cash_deposit": 20,
        "cash_not_received": 30,
    }


def test_split_has_no_overlap_and_preserves_all_rows() -> None:
    dataset = make_dataset(
        {
            "cash_withdrawal": 100,
            "cash_deposit": 100,
            "cash_not_received": 100,
        }
    )

    original_rows = [row.copy() for row in dataset.rows]

    result = stratified_train_validation_split(dataset)

    train_texts = {row["text"] for row in result.train.rows}
    validation_texts = {row["text"] for row in result.validation.rows}
    original_texts = {row["text"] for row in dataset.rows}

    assert train_texts.isdisjoint(validation_texts)
    assert train_texts | validation_texts == original_texts

    assert len(result.train.rows) + len(result.validation.rows) == len(dataset.rows)

    assert dataset.rows == original_rows


def test_split_preserves_original_labels() -> None:
    dataset = make_dataset(
        {
            "Refund_not_showing_up": 100,
            "reverted_card_payment?": 100,
        }
    )

    result = stratified_train_validation_split(dataset)

    assert "Refund_not_showing_up" in result.validation.category_counts
    assert "reverted_card_payment?" in result.validation.category_counts


@pytest.mark.parametrize(
    "fraction",
    [0, 1, -0.1, 1.1],
)
def test_invalid_validation_fraction_raises_error(
    fraction: float,
) -> None:
    dataset = make_dataset({"cash_withdrawal": 10})

    with pytest.raises(ValueError, match="between 0 and 1"):
        stratified_train_validation_split(
            dataset,
            validation_fraction=fraction,
        )


def test_empty_dataset_raises_error() -> None:
    dataset = DatasetInfo(
        path=Path("train.csv"),
        rows=[],
        columns=["text", "category"],
        category_counts=Counter(),
    )

    with pytest.raises(ValueError, match="empty dataset"):
        stratified_train_validation_split(dataset)


def test_category_with_one_example_raises_error() -> None:
    dataset = make_dataset(
        {
            "cash_withdrawal": 10,
            "cash_deposit": 1,
        }
    )

    with pytest.raises(ValueError, match="at least two examples"):
        stratified_train_validation_split(dataset)


def test_too_small_fraction_raises_error() -> None:
    dataset = make_dataset(
        {
            "cash_withdrawal": 10,
            "cash_deposit": 10,
            "cash_not_received": 10,
        }
    )

    with pytest.raises(ValueError, match="too small"):
        stratified_train_validation_split(
            dataset,
            validation_fraction=0.01,
        )
