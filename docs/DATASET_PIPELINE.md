# Banking77 Dataset Pipeline

## 1. Purpose

This document describes the implemented Banking77 dataset pipeline used by
Banking Intent Intelligence.

The pipeline provides:
- Loading of the official Banking77 training and test CSV files.
- Dataset integrity validation.
- Class distribution analysis.
- Reproducible stratified training/validation splitting.

The official test split is reserved for final evaluation and must remain
separate from training and validation.

## 2. Dataset Location and Structure

The dataset files are stored at:

```text
data/
└── raw/
    ├── train.csv
    └── test.csv
```

Both CSV files contain the following columns:

| Column | Description |
|---|---|
| `text` | Banking-related customer utterance |
| `category` | Intent label associated with the utterance |

Observed dataset dimensions:

| Split | Rows | Categories |
|---|---:|---:|
| Official training | 10,003 | 77 |
| Official test | 3,080 | 77 |

These are the observed dimensions of the current files. The validator checks
structural integrity and category coverage but does not enforce fixed row
counts.

## 3. Pipeline Module Responsibilities

Implementation is located in `src/banking_intent/data/`.

| Module | Responsibility |
|---|---|
| `loader.py` | Loads the official training and test CSV files and returns a `Banking77Dataset`. |
| `validation.py` | Checks file readability, schema, empty values, duplicates, category coverage, label formatting, and cross-split overlap. |
| `distribution.py` | Calculates per-category frequencies and class distribution statistics. |
| `splitting.py` | Creates a reproducible stratified training/validation split from the official training data. |

### 3.1 Dataset loader

The loader uses these default paths:

- `data/raw/train.csv`
- `data/raw/test.csv`

Example:

```python
from banking_intent.data.loader import load_banking77_dataset

dataset = load_banking77_dataset()

print("Training rows:", len(dataset.train.rows))
print("Test rows:", len(dataset.test.rows))
```

The loader reads the existing CSV files and returns separate training and
test dataset information. It does not modify the source files.

### 3.2 Dataset validation

Run validation from the repository root:

```bash
uv run python -m banking_intent.data.validation
```

Custom dataset paths can be provided using `--train` and `--test`:

```bash
uv run python -m banking_intent.data.validation \
  --train data/raw/train.csv \
  --test data/raw/test.csv
```

The validator checks:

1. Training and test files exist and are readable.
2. Both datasets are non-empty.
3. Required columns `text` and `category` are present.
4. Text and category values are not empty or whitespace-only.
5. Duplicate complete rows are absent within each split.
6. Duplicate messages are absent within each split.
7. Each split contains 77 distinct categories.
8. Category label formatting follows the expected convention.
9. Training and test splits contain the same category set.
10. Exact message-text overlap between training and test is absent.

#### Validation warnings

Label-format findings are warnings rather than errors.

The current dataset contains these unusual but valid labels:

- `Refund_not_showing_up`
- `reverted_card_payment?`

The validator preserves these original labels instead of normalizing them.

The validation report considers error-severity failures when determining
whether the dataset is valid. Warnings do not independently make the report
invalid.

The validation command returns:
- Exit code `0` when validation succeeds.
- Exit code `1` when validation fails.

### 3.3 Class distribution analysis

Run the distribution report:

```bash
uv run python -m banking_intent.data.distribution
```

The analysis reports:

- Total message count.
- Number of intent categories.
- Per-category message counts.
- Minimum and maximum class counts.
- Mean and median class counts.
- Imbalance ratio, calculated as maximum count divided by minimum count.

Observed statistics:

| Metric | Training | Test |
|---|---:|---:|
| Messages | 10,003 | 3,080 |
| Categories | 77 | 77 |
| Minimum class count | 35 | 40 |
| Maximum class count | 187 | 40 |
| Mean class count | 129.91 | 40.00 |
| Median class count | 127.00 | 40.00 |
| Imbalance ratio | 5.34 | 1.00 |

The training split is imbalanced, with class counts ranging from 35 to 187.
The official test split contains exactly 40 examples per category.

## 4. Stratified Training/Validation Split

### 4.1 Approved split configuration

Only the official training split is divided into new training and validation
subsets.

| Parameter | Value |
|---|---:|
| Source | Official training split |
| Training portion | 90% |
| Validation portion | 10% |
| Stratification column | `category` |
| Random seed | 42 |
| Allocation method | Largest remainder |

The official test split is not an input to this operation.

### 4.2 Allocation procedure

The splitting implementation performs the following operations:

1. Calculates the target validation size using the ceiling of the requested
   validation fraction multiplied by the total number of training rows.
2. Calculates proportional validation quotas for each category.
3. Takes the floor of each category quota.
4. Distributes remaining validation examples using the largest fractional
   remainders.
5. Resolves equal fractional remainders alphabetically by category name.
6. Ensures that each category retains at least one training example.
7. Uses a deterministic random generator initialized with the configured
   seed to shuffle indices within categories.
8. Constructs the resulting datasets while preserving original row order.

The implementation requires at least two examples per category. It raises an
error when a valid split cannot be produced or when a category receives no
validation examples.

### 4.3 Reproducing the split

Run this command from the repository root:

```bash
uv run python - <<'PY'
from banking_intent.data.loader import load_banking77_dataset
from banking_intent.data.splitting import stratified_train_validation_split

dataset = load_banking77_dataset()

result = stratified_train_validation_split(
    dataset.train,
    validation_fraction=0.10,
    random_seed=42,
)

print("Source training rows:", len(dataset.train.rows))
print("New training rows:", len(result.train.rows))
print("Validation rows:", len(result.validation.rows))
print("Training categories:", len(result.train.category_counts))
print("Validation categories:", len(result.validation.category_counts))
print(
    "Validation class-count range:",
    min(result.validation.category_counts.values()),
    "to",
    max(result.validation.category_counts.values()),
)
PY
```

### 4.4 Observed split result

The current implementation produces:

| Result | Rows |
|---|---:|
| Source official training split | 10,003 |
| New training subset | 9,002 |
| Validation subset | 1,001 |

Both resulting subsets contain all 77 categories.

The validation class counts range from 4 to 19 examples per category.

The validation target is 1,001 rather than 1,000 because the implementation
uses ceiling allocation:

`ceil(10,003 × 0.10) = 1,001`

The split is reproducible when the source dataset, validation fraction, and
random seed remain unchanged.

## 5. Why the Official Test Split Must Remain Untouched

The official test split is reserved for final model evaluation.

Using it for training, validation, hyperparameter selection, early stopping,
or repeated development decisions would introduce evaluation leakage and
could produce overly optimistic performance estimates.

Therefore:

- Pass `dataset.train` to the stratified splitting function.
- Use the resulting training subset for model fitting.
- Use the resulting validation subset for development and model selection.
- Keep `dataset.test` separate for final evaluation.
- Do not tune model behavior based on official test results.

This separation supports a fair comparison between classical machine-learning
baselines, the fine-tuned Qwen model, and hosted LLM baselines.

## 6. Integrity and Reproducibility

Important pipeline guarantees and limitations:

- Source CSV files are loaded without modifying their contents.
- Validation reports structural and integrity problems before modeling.
- Unusual category labels are reported rather than silently normalized.
- Class distribution analysis exposes class imbalance.
- Stratification preserves representation across intent categories.
- Random seed `42` makes the approved split reproducible.
- The official test split remains outside the training/validation split.
- The validator does not enforce fixed row counts; observed dimensions are
  documented separately.

## 7. Verification Commands

Run these commands from the repository root:

```bash
uv run python -m banking_intent.data.validation
uv run python -m banking_intent.data.distribution
uv run pytest
uv run ruff check .
```

Reported verification results for the current implementation:

- Dataset validation: 18 passed checks, 0 failed checks, and 2 warnings.
- Test suite: 31 passed.
- Ruff: all checks passed.

Re-run these commands after modifying the pipeline or its documentation to
confirm that the current repository state still behaves as described.
