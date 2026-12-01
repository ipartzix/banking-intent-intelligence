"""Analyze class distribution in the Banking77 dataset."""

from dataclasses import dataclass
from statistics import mean, median

from banking_intent.data.loader import load_banking77_dataset
from banking_intent.data.validation import DatasetInfo


@dataclass(frozen=True)
class ClassDistribution:
    """Summary statistics for intent-class frequencies."""

    class_counts: dict[str, int]
    total_messages: int
    total_classes: int
    min_count: int
    max_count: int
    mean_count: float
    median_count: float
    imbalance_ratio: float


def analyze_class_distribution(dataset: DatasetInfo) -> ClassDistribution:
    """Calculate class-frequency statistics without modifying the dataset."""
    counts = dict(sorted(dataset.category_counts.items()))

    if not counts:
        raise ValueError("Cannot analyze class distribution: no categories found.")

    if any(count <= 0 for count in counts.values()):
        raise ValueError("Category counts must all be positive.")

    frequencies = list(counts.values())
    minimum = min(frequencies)
    maximum = max(frequencies)

    return ClassDistribution(
        class_counts=counts,
        total_messages=sum(frequencies),
        total_classes=len(counts),
        min_count=minimum,
        max_count=maximum,
        mean_count=mean(frequencies),
        median_count=median(frequencies),
        imbalance_ratio=maximum / minimum,
    )


def main() -> None:
    """Print class distribution for the official train and test splits."""
    dataset = load_banking77_dataset()

    train = analyze_class_distribution(dataset.train)
    test = analyze_class_distribution(dataset.test)

    print("BANKING77 CLASS DISTRIBUTION")
    print("=" * 55)
    print(f"{'Intent':<32}{'Train':>10}{'Test':>10}")
    print("-" * 55)

    for label in train.class_counts:
        print(
            f"{label:<32}"
            f"{train.class_counts[label]:>10}"
            f"{test.class_counts.get(label, 0):>10}"
        )

    for name, result in (("TRAIN", train), ("TEST", test)):
        print(f"\n{name} SUMMARY")
        print("-" * 35)
        print(f"Messages:       {result.total_messages}")
        print(f"Classes:        {result.total_classes}")
        print(f"Minimum/class:  {result.min_count}")
        print(f"Maximum/class:  {result.max_count}")
        print(f"Mean/class:     {result.mean_count:.2f}")
        print(f"Median/class:   {result.median_count:.2f}")
        print(f"Imbalance ratio:{result.imbalance_ratio:>8.2f}")


if __name__ == "__main__":
    main()
