"""Create reproducible stratified training and validation subsets."""

import random
from collections import Counter, defaultdict
from dataclasses import dataclass
from math import ceil, floor
from pathlib import Path

from banking_intent.data.validation import DatasetInfo

DEFAULT_VALIDATION_FRACTION = 0.10
DEFAULT_RANDOM_SEED = 42


@dataclass
class DatasetSplit:
    """Hold the training and validation subsets from one source dataset."""

    train: DatasetInfo
    validation: DatasetInfo


def stratified_train_validation_split(
    dataset: DatasetInfo,
    validation_fraction: float = DEFAULT_VALIDATION_FRACTION,
    random_seed: int = DEFAULT_RANDOM_SEED,
) -> DatasetSplit:
    """Split a dataset into reproducible, stratified training and validation sets.

    The input dataset is not modified. Every category must have at least
    two examples so that it can be represented in both resulting subsets.

    Validation allocation uses the largest-remainder method to achieve
    the requested overall validation size while keeping per-category
    allocations as close as possible to the requested fraction.

    Args:
        dataset: The dataset to split. Supply the official training data only.
        validation_fraction: Fraction of rows assigned to validation.
        random_seed: Fixed seed controlling row selection within categories.

    Returns:
        A DatasetSplit containing the training and validation subsets.

    Raises:
        ValueError: If the fraction, dataset, categories, or allocation
            is invalid.
    """
    if not 0 < validation_fraction < 1:
        raise ValueError("validation_fraction must be between 0 and 1.")

    if not dataset.rows:
        raise ValueError("Cannot split an empty dataset.")

    if "category" not in dataset.columns:
        raise ValueError("Dataset must contain a 'category' column.")

    rows_by_category: dict[str, list[int]] = defaultdict(list)

    for index, row in enumerate(dataset.rows):
        category = row.get("category")

        if not category:
            raise ValueError(f"Row {index} has a missing or empty category.")

        rows_by_category[category].append(index)

    category_counts = {
        category: len(indices) for category, indices in rows_by_category.items()
    }

    insufficient_categories = [
        category for category, count in category_counts.items() if count < 2
    ]

    if insufficient_categories:
        raise ValueError(
            "Every category must contain at least two examples. "
            f"Insufficient categories: {sorted(insufficient_categories)}"
        )

    target_validation_size = ceil(len(dataset.rows) * validation_fraction)

    # Calculate initial per-category allocations.
    validation_counts = {
        category: floor(count * validation_fraction)
        for category, count in category_counts.items()
    }

    remainders = {
        category: (count * validation_fraction) - validation_counts[category]
        for category, count in category_counts.items()
    }

    # Distribute remaining validation rows by largest fractional remainder.
    remaining = target_validation_size - sum(validation_counts.values())

    ranked_categories = sorted(
        category_counts,
        key=lambda category: (-remainders[category], category),
    )

    for category in ranked_categories:
        if remaining == 0:
            break

        if validation_counts[category] < category_counts[category] - 1:
            validation_counts[category] += 1
            remaining -= 1

    if remaining:
        raise ValueError(
            "Unable to allocate the requested validation size "
            "while retaining every category in both subsets."
        )

    missing_validation_categories = [
        category for category, count in validation_counts.items() if count == 0
    ]

    if missing_validation_categories:
        raise ValueError(
            "The validation fraction is too small to represent every "
            "category. Increase validation_fraction. "
            f"Missing categories: {sorted(missing_validation_categories)}"
        )

    # Select validation indices independently within each category.
    rng = random.Random(random_seed)
    validation_indices: set[int] = set()

    for category in sorted(rows_by_category):
        indices = rows_by_category[category].copy()
        rng.shuffle(indices)

        selected = indices[: validation_counts[category]]
        validation_indices.update(selected)

    # Preserve the original relative order in both resulting subsets.
    train_rows = [
        row for index, row in enumerate(dataset.rows) if index not in validation_indices
    ]

    validation_rows = [
        row for index, row in enumerate(dataset.rows) if index in validation_indices
    ]

    def create_subset(rows: list[dict[str, str]]) -> DatasetInfo:
        """Build subset metadata without changing the source dataset."""
        return DatasetInfo(
            path=Path(dataset.path),
            rows=rows,
            columns=dataset.columns.copy(),
            category_counts=Counter(row["category"] for row in rows),
        )

    return DatasetSplit(
        train=create_subset(train_rows),
        validation=create_subset(validation_rows),
    )
