"""Analyze text length characteristics in the Banking77 dataset."""

from dataclasses import dataclass
from statistics import mean, median

from banking_intent.data.validation import DatasetInfo


@dataclass(frozen=True)
class LengthStatistics:
    """Summary statistics for a collection of text lengths."""

    count: int
    min_length: int
    max_length: int
    mean_length: float
    median_length: float


@dataclass(frozen=True)
class CategoryTextLength:
    """Text-length statistics for one intent category."""

    message_count: int
    characters: LengthStatistics
    words: LengthStatistics


@dataclass(frozen=True)
class TextLengthAnalysis:
    """Overall and per-category text-length analysis."""

    message_count: int
    characters: LengthStatistics
    words: LengthStatistics
    per_category: dict[str, CategoryTextLength]


def _calculate_statistics(lengths: list[int]) -> LengthStatistics:
    """Calculate descriptive statistics for a list of lengths."""
    if not lengths:
        raise ValueError("Cannot calculate statistics for an empty collection.")

    return LengthStatistics(
        count=len(lengths),
        min_length=min(lengths),
        max_length=max(lengths),
        mean_length=mean(lengths),
        median_length=median(lengths),
    )


def analyze_text_length(dataset: DatasetInfo) -> TextLengthAnalysis:
    """Analyze character and word counts overall and by intent category.

    Character counts include spaces and punctuation. Word counts use
    whitespace-separated tokens through str.split().

    The input dataset is never modified.
    """
    if not dataset.rows:
        raise ValueError("Cannot analyze text length: dataset is empty.")

    category_characters: dict[str, list[int]] = {}
    category_words: dict[str, list[int]] = {}

    all_characters: list[int] = []
    all_words: list[int] = []

    for index, row in enumerate(dataset.rows):
        text = row.get("text")
        category = row.get("category")

        if not isinstance(text, str) or not text.strip():
            raise ValueError(f"Invalid or empty text at row {index}.")

        if not isinstance(category, str) or not category.strip():
            raise ValueError(f"Invalid or empty category at row {index}.")

        character_count = len(text)
        word_count = len(text.split())

        all_characters.append(character_count)
        all_words.append(word_count)

        category_characters.setdefault(category, []).append(character_count)
        category_words.setdefault(category, []).append(word_count)

    per_category = {
        category: CategoryTextLength(
            message_count=len(category_characters[category]),
            characters=_calculate_statistics(category_characters[category]),
            words=_calculate_statistics(category_words[category]),
        )
        for category in sorted(category_characters)
    }

    return TextLengthAnalysis(
        message_count=len(dataset.rows),
        characters=_calculate_statistics(all_characters),
        words=_calculate_statistics(all_words),
        per_category=per_category,
    )
