"""Load the official Banking77 train and test CSV files."""

from dataclasses import dataclass
from pathlib import Path

from banking_intent.data.validation import DatasetInfo, load_csv

DEFAULT_TRAIN_PATH = Path("data/raw/train.csv")
DEFAULT_TEST_PATH = Path("data/raw/test.csv")


@dataclass
class Banking77Dataset:
    """Hold the loaded Banking77 training and test splits."""

    train: DatasetInfo
    test: DatasetInfo


def load_banking77_dataset(
    train_path: Path = DEFAULT_TRAIN_PATH,
    test_path: Path = DEFAULT_TEST_PATH,
) -> Banking77Dataset:
    """Load both official Banking77 CSV splits without modifying them.

    Args:
        train_path: Path to the training CSV.
        test_path: Path to the test CSV.

    Returns:
        A Banking77Dataset containing the training and test data.

    Raises:
        FileNotFoundError: If either dataset file does not exist.
        ValueError: If either CSV has no header.
        csv.Error: If CSV parsing fails.
    """
    train = load_csv(train_path)
    test = load_csv(test_path)

    return Banking77Dataset(train=train, test=test)
