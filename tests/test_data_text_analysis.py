"""Tests for Banking77 text-length analysis."""

from pathlib import Path

import pytest

from banking_intent.data.text_analysis import analyze_text_length
from banking_intent.data.validation import DatasetInfo


def make_dataset(rows: list[dict[str, str]]) -> DatasetInfo:
    """Create a minimal dataset for text-analysis tests."""
    return DatasetInfo(
        path=Path("test.csv"),
        rows=rows,
        columns=["text", "category"],
    )


def test_text_analysis_calculates_correct_statistics() -> None:
    dataset = make_dataset(
        [
            {"text": "Hello world", "category": "cash_withdrawal"},
            {"text": "Card declined", "category": "cash_withdrawal"},
            {"text": "Payment failed today", "category": "cash_deposit"},
        ]
    )

    result = analyze_text_length(dataset)

    assert result.message_count == 3

    assert result.characters.count == 3
    assert result.characters.min_length == 11
    assert result.characters.max_length == 20
    assert result.characters.mean_length == pytest.approx(14.67, abs=0.01)
    assert result.characters.median_length == 13

    assert result.words.count == 3
    assert result.words.min_length == 2
    assert result.words.max_length == 3
    assert result.words.mean_length == pytest.approx(2.33, abs=0.01)
    assert result.words.median_length == 2

    assert result.per_category["cash_withdrawal"].message_count == 2
    assert result.per_category["cash_deposit"].message_count == 1


def test_text_analysis_sorts_categories() -> None:
    dataset = make_dataset(
        [
            {"text": "Message one", "category": "zebra"},
            {"text": "Message two", "category": "apple"},
        ]
    )

    result = analyze_text_length(dataset)

    assert list(result.per_category) == ["apple", "zebra"]


def test_text_analysis_preserves_category_labels() -> None:
    dataset = make_dataset(
        [
            {"text": "Refund is missing", "category": "Refund_not_showing_up"},
            {"text": "Payment reversed", "category": "reverted_card_payment?"},
        ]
    )

    result = analyze_text_length(dataset)

    assert "Refund_not_showing_up" in result.per_category
    assert "reverted_card_payment?" in result.per_category


def test_text_analysis_rejects_empty_dataset() -> None:
    dataset = make_dataset([])

    with pytest.raises(ValueError, match="dataset is empty"):
        analyze_text_length(dataset)


@pytest.mark.parametrize(
    "row",
    [
        {"text": "", "category": "cash_withdrawal"},
        {"text": "   ", "category": "cash_withdrawal"},
        {"text": "Valid message", "category": ""},
        {"text": "Valid message", "category": "   "},
    ],
)
def test_text_analysis_rejects_empty_values(
    row: dict[str, str],
) -> None:
    dataset = make_dataset([row])

    with pytest.raises(ValueError):
        analyze_text_length(dataset)
