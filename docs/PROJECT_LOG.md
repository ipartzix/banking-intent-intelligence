# Banking Intent Intelligence — Project Log & AI Handoff

**Repository:** `ipartzix/banking-intent-intelligence`
**Project status:** Phase 0 completed; Phase 1 dataset engineering in progress.
**Last updated:** 1 December 2026
**Purpose:** Maintain the verified project history, technical decisions, current implementation state, and handoff context for future AI-assisted development.

> **State accuracy:** This log records work and command outputs reported by the project owner. It does not imply that uncommitted local changes have been committed or pushed. Always inspect the live repository and Git status before making changes.

---

## 1. Project Overview

**Project name:** Banking Intent Intelligence
**Repository:** `https://github.com/ipartzix/banking-intent-intelligence`

### Objective

Build an end-to-end banking customer intent classification system using:

- The Banking77 dataset with 77 intent classes.
- `Qwen/Qwen3-0.6B` as the small language model.
- LoRA fine-tuning using Hugging Face PEFT.
- Classical machine-learning baselines.
- A hosted Gemini Flash / Flash-Lite comparison.
- Evaluation, error analysis, and experiment tracking.
- FastAPI for inference, Gradio for the UI, Docker for containerization.
- Hugging Face for model hosting and deployment.

The project should demonstrate practical ML engineering, reproducible experimentation, model evaluation, and deployment, not only model training.

### Research objective

Empirically compare classical ML approaches, a frozen small language model, a LoRA-fine-tuned small language model, and a hosted Gemini baseline for banking intent classification.

The research must not assume in advance that Qwen, LoRA, Gemini, or a classical baseline will perform best. Conclusions must be based on measured results.

### Approved comparison methodology

- Use the official Banking77 training and test splits.
- Preserve the official test split. Do not train, tune, early-stop, or iteratively select models using official test examples.
- Create a stratified validation split from the official training data using a fixed seed for development and model selection.
- For the approved model comparison, sample a fixed set of 400 messages once from the official test split using seed `42`.
- Preserve the sampled example IDs and order, and use exactly the same 400 examples for all compared models and scaling runs.
- Evaluate training-data fractions of 10%, 25%, 50%, and 100%.
- The Gemini prompt includes the 77 allowed intent labels. The Qwen inference prompt does not.
- Keep the full official test set distinct from the fixed 400-message comparison subset. Clearly identify which evaluation a reported result represents.
- **Sample-size caveat:** the 400-message sample averages about 5.2 messages per class (400 / 77), so per-class results on it will be noisy. Report this in the limitations.
- **Small-class caveat:** the smallest training classes are `contactless_not_working` (35), `virtual_card_not_working` (41), `card_acceptance` (59) and `card_swallowed` (61). At a 10% fraction they will have only a few examples each, so the 10% run will be noisy on them.

Record exact model identifiers/revisions, sample IDs, predictions, metrics, prompt/template, token counts, latency, cost, hardware, software versions, and failures. Do not fabricate or estimate results.

---

## 2. Development Environment

| Component | Configuration |
|---|---|
| Operating system | Pop!_OS |
| IDE | Zed |
| Python | 3.11 |
| Package manager | `uv` |
| Version control | Git |
| Repository hosting | GitHub |
| Local machine | Dell Latitude 3480 |
| Processor | Intel Core i5-6200U |
| RAM | 8 GB |
| Dedicated GPU | Not available |

### Hardware constraints

- Use the local machine for development, classical ML, data inspection, tests, API development, and documentation.
- Use Kaggle GPU or Google Colab for transformer fine-tuning.
- Avoid installing large GPU-training dependencies locally without a clear need.
- Do not commit datasets, model weights, or checkpoints to Git.

---

## 3. Naming Conventions

| Component | Name |
|---|---|
| GitHub repository | `banking-intent-intelligence` |
| Python distribution | `banking-intent` |
| Python package | `banking_intent` |
| CLI command | `banking-intent` |

---

## 4. Technical Decisions

| Area | Decision |
|---|---|
| Dataset | Official Banking77 |
| Number of intent classes | 77 |
| Small language model | `Qwen/Qwen3-0.6B` |
| Fine-tuning | LoRA |
| Fine-tuning library | Hugging Face PEFT |
| Classical baseline 1 | TF-IDF + Logistic Regression |
| Classical baseline 2 | TF-IDF + Multinomial Naive Bayes |
| Hosted baseline | Gemini Flash / Flash-Lite |
| API | FastAPI |
| UI | Gradio |
| Containerization | Docker |
| Experiment environment | Kaggle GPU / Google Colab for GPU work |
| Deployment target | Hugging Face Spaces |
| Development workflow | GitHub + `uv` |

These are the current project decisions. Any proposed change must be justified and documented before implementation.

### Dataset acquisition decision

The official CSV files already exist locally at `data/raw/train.csv` and `data/raw/test.csv`. The project instructions say not to download them again unless the owner reports a problem or a reproducibility check requires it. The implementation therefore reads the existing files. A downloader module and a dataset-specific loading dependency have not been added; they are deferred, not completed.

### Label handling decision

Original Banking77 label strings are preserved exactly. Two labels look unusual but are confirmed real classes with normal counts: `Refund_not_showing_up` (162 train, 40 test) and `reverted_card_payment?` (161 train, 40 test). All label comparison in evaluation uses exact string matching.

---

## 5. Completed Work

### Phase 0 — Repository and Package Foundation

**Status: Completed**

- [x] Selected repository name; created and cloned the GitHub repository.
- [x] Connected Git remote through SSH.
- [x] Created, committed and pushed the initial README.
- [x] Initialized Python package using `uv init --package`.
- [x] Installed and pinned Python 3.11 through `uv`.
- [x] Configured project metadata and CLI entry point in `pyproject.toml`.
- [x] Created package initialization file and initial package test.
- [x] Installed pytest and Ruff; configured linting, formatting and pytest.
- [x] Created `.gitignore`; verified cache directories are ignored.
- [x] Created initial source package structure and data/artifacts placeholders.
- [x] Verified CLI help and version commands, lint, formatting and the initial test suite.

#### Phase 0 verification

Commands reported as successful:

```bash
uv sync
uv run banking-intent --help
uv run banking-intent --version
uv run ruff check .
uv run ruff format --check .
uv run pytest
git check-ignore .pytest_cache .ruff_cache
```

Reported results: CLI help displayed correctly; version returned `banking-intent 0.1.0`; Ruff and formatting checks passed; 1 test passed; `.pytest_cache` and `.ruff_cache` confirmed ignored.

#### Phase 0 Git history

Observed in `git log` on 1 Dec 2026:

```text
c83c269 docs: add project progress log and AI handoff   (HEAD -> main, origin/main)
6a7635f chore: initialize Python package and development tooling
f733a96 feat(docs): add initial README
```

---

## 6. Current Repository Structure

Known structure, updated for the data modules and tests reported as implemented. Verify with `find` before relying on it.

```text
banking-intent-intelligence/
├── artifacts/
│   └── .gitkeep
├── configs/
├── data/
│   ├── raw/
│   │   ├── train.csv
│   │   └── test.csv
│   └── README.md
├── docs/
│   ├── AI_AGENT_INSTRUCTIONS.md
│   └── PROJECT_LOG.md
├── notebooks/
├── reports/
├── scripts/
├── src/
│   └── banking_intent/
│       ├── __init__.py
│       ├── cli.py
│       ├── api/
│       │   └── __init__.py
│       ├── baselines/
│       │   └── __init__.py
│       ├── data/
│       │   ├── __init__.py
│       │   ├── loader.py
│       │   ├── validation.py
│       │   ├── distribution.py
│       │   └── splitting.py
│       ├── evaluation/
│       │   └── __init__.py
│       ├── models/
│       │   └── __init__.py
│       ├── training/
│       │   └── __init__.py
│       └── utils/
│           └── __init__.py
├── tests/
│   ├── test_package.py
│   ├── test_data_loader.py
│   ├── test_data_validation.py
│   ├── test_data_distribution.py
│   └── test_data_splitting.py
├── .gitignore
├── .python-version
├── README.md
├── pyproject.toml
└── uv.lock
```

`data/raw/` is local data and must remain ignored by Git.

---

## 7. Current Package Configuration

- Distribution: `banking-intent`; import: `banking_intent`; version: `0.1.0`
- Python requirement: `>=3.11,<3.12`; build backend: `uv_build`
- CLI entry point: `banking-intent = "banking_intent.cli:main"`
- Development tools: pytest, Ruff (line length 88, target Python 3.11, rules E, F, I, UP)

No runtime dependency was added for the dataset loading, validation or distribution modules. They use the Python standard library and the existing tooling.

---

## 8. Phase Status and Pending Work

### Phase 1 — Dataset Engineering

**Status: In progress**

#### Objective

Establish a reliable, reproducible dataset pipeline for Banking77. Ensure that the official dataset is loaded, validated, analyzed, and split correctly before beginning model development.

#### Completed

- [x] Load the existing official Banking77 training and test CSV files.
- [x] Inspect dataset columns, row counts, and structure.
- [x] Validate the required `text` and `category` columns.
- [x] Validate that all 77 intent classes are present in both splits.
- [x] Check missing and empty text/category values.
- [x] Check duplicate rows and duplicate messages within each split.
- [x] Check train/test category consistency and exact text overlap.
- [x] Preserve original category strings without normalization.
- [x] Preserve the official test split; source files are read-only.
- [x] Implement a reusable local dataset loader.
- [x] Implement dataset validation checks.
- [x] Implement class distribution analysis for training and test data.
- [x] Add tests for loading, validation, and distribution analysis.
- [x] Run the current test suite and code-quality checks.
- [x] Implement a reproducible stratified 90/10 validation split using seed 42.
- [x] Add tests for split reproducibility, stratification, disjointness, and complete row accounting.

#### Pending

- [ ] Document the dataset loading, validation, and splitting pipeline.
- [ ] Review whether any additional dataset-integrity checks are necessary.

#### Approved validation methodology

| Parameter | Decision |
|---|---|
| Source | Official Banking77 training split |
| Training portion | 90% |
| Validation portion | 10% |
| Splitting method | Stratified sampling |
| Stratification column | `category` |
| Random seed | 42 (approved by owner) |
| Official test split | Untouched |

**Implementation results:**

- Training subset: 9,002 messages.
- Validation subset: 1,001 messages.
- Both subsets contain all 77 intent classes.
- Training and validation subsets have no overlapping messages.
- All 10,003 original training messages are accounted for.
- The official test CSV remains unchanged.

**Important dataset separation rules:**

1. Create the validation split exclusively from the official training data.
2. Preserve the official test data without modification.
3. Never use the official test split for training, hyperparameter tuning, or model selection.
4. Ensure that training and validation examples do not overlap.
5. Preserve original intent labels exactly.
6. Make the split reproducible using the approved fixed seed.

The validation-split seed is separate from the seed `42` used for the fixed 400-message evaluation subset from the official test data.

#### Implemented files

```text
│       ├── data/
│       │   ├── __init__.py
│       │   ├── loader.py
│       │   ├── validation.py
│       │   ├── distribution.py
│       │   └── splitting.py
│
├── tests/
│   ├── test_package.py
│   ├── test_data_loader.py
│   ├── test_data_validation.py
│   ├── test_data_distribution.py
│   └── test_data_splitting.py
```

#### Verified dataset facts

| Metric | Training | Test |
|---|---:|---:|
| Messages | 10,003 | 3,080 |
| Intent classes | 77 | 77 |
| Minimum class count | 35 | 40 |
| Maximum class count | 187 | 40 |
| Mean class count | 129.91 | 40.00 |
| Median class count | 127 | 40 |
| Imbalance ratio (max / min) | 5.34 | 1.00 |

**Additional observations:**

- Both splits contain the same 77 categories.
- No missing text or category values were detected.
- No duplicate rows or duplicate messages were detected within either split.
- No exact text overlap was detected between training and test data.
- The official test split contains exactly 40 messages per category.
- The official training split is imbalanced, with class counts ranging from 35 to 187.
- `Refund_not_showing_up` contains 162 training examples and 40 test examples.
- `reverted_card_payment?` contains 161 training examples and 40 test examples.
- These unusual label strings are valid dataset labels and must remain unchanged.

**Smallest training classes:**

| Intent | Training examples |
|---|---:|
| `contactless_not_working` | 35 |
| `virtual_card_not_working` | 41 |
| `card_acceptance` | 59 |
| `card_swallowed` | 61 |

**Largest training class:**

| Intent | Training examples |
|---|---:|
| `card_payment_fee_charged` | 187 |

#### Latest verification results

**Date:** 1 December 2026
**Source:** Owner-reported command output.

| Command | Result |
|---|---|
| `uv run ruff check .` | All checks passed |
| `uv run ruff format --check .` | 21 files already formatted |
| `uv run pytest -q` | 18 passed |
| `uv run python -m banking_intent.data.validation` | 18 checks passed, 0 failed, 2 warnings |
| `uv run python -m banking_intent.data.distribution` | Output matches the recorded dataset statistics |

The two validation warnings concern unusual label strings. They are informational and do not indicate invalid categories.

#### Stratified split verification — 1 December 2026

**Source:** Owner-reported terminal output.

| Command or check | Result |
|---|---|
| `uv run ruff check .` | All checks passed |
| `uv run ruff format --check .` | 22 files already formatted |
| `uv run pytest -q` | 31 passed |
| `git diff --check` | Passed |
| `git diff --cached --check` | Passed |
| Real Banking77 integration test | Passed |

**Integration results:**

- Training subset: 9,002 messages.
- Validation subset: 1,001 messages.
- Training classes: 77.
- Validation classes: 77.
- Random seed: 42.
- Training/validation overlap: 0.
- Official test file: unchanged.
- All 10,003 training messages accounted for.

**Implementation files:**

- `src/banking_intent/data/splitting.py`
- `tests/test_data_splitting.py`

**Implementation decision:** Use a reproducible stratified split with the largest-remainder allocation method. Preserve original category labels and source dataset contents.

**Git:** No commit or push reported.

#### Deferred decisions

The following items are intentionally deferred because they are not currently required:

- Dataset download module: local official CSV files already exist.
- Additional dataset-loading dependency: the current implementation does not require one.

Reassess these only if a concrete engineering requirement emerges.


#### Phase completion criteria

- [x] The reproducible stratified validation split is implemented.
- [x] All split-related tests pass.
- [ ] Dataset pipeline documentation is complete.
- [x] Ruff linting and formatting checks pass.
- [x] The complete test suite passes.
- [x] The project log is updated with actual implementation and verification results.

#### Immediate next task

**Document the Banking77 dataset pipeline.**

Document how the project loads, validates, analyzes, and splits the official Banking77 dataset. Include module responsibilities, execution commands, validation rules, and the approved 90/10 split configuration.

Do not begin classical ML baseline implementation until Phase 1 is complete.

### Phase 2 — Exploratory Data Analysis — Not started

- [ ] Dataset statistics report beyond the current class-frequency summary.
- [ ] Intent distribution visualization.
- [ ] Text length analysis.
- [ ] Additional duplicate/cross-split analysis if needed.
- [ ] Class imbalance analysis and interpretation.
- [ ] Save EDA findings in reports.

### Phase 3 — Classical ML Baselines — Not started

- [ ] Define reusable preprocessing and label handling.
- [ ] TF-IDF + Logistic Regression.
- [ ] TF-IDF + Multinomial Naive Bayes.
- [ ] Select model settings using validation data only.
- [ ] Evaluate on the approved evaluation split(s).
- [ ] Save configurations, predictions and baseline metrics.

### Phase 4 — Transformer Baseline — Not started

- [ ] Inspect and load `Qwen/Qwen3-0.6B`.
- [ ] Implement a reusable inference pipeline.
- [ ] Establish frozen-model baseline.
- [ ] Evaluate with the approved prompt and comparison protocol.
- [ ] Record model revision, tokenizer, decoding settings, runtime and hardware.

### Phase 5 — LoRA Fine-Tuning — Not started

- [ ] Configure remote GPU training environment.
- [ ] Prepare a reproducible Kaggle or Colab training notebook.
- [ ] Inspect model architecture and LoRA target modules.
- [ ] Implement and validate LoRA configuration.
- [ ] Validate a small training batch, label mapping, loss masking and loss behavior.
- [ ] Train using documented settings.
- [ ] Save adapter, tokenizer/configuration references and training metadata.
- [ ] Record all training parameters and hardware details.

### Phase 6 — Model Evaluation — Not started

- [ ] Accuracy, macro-F1, weighted-F1.
- [ ] Per-class precision, recall and F1; confusion matrix.
- [ ] Error and failure-case analysis; invalid prediction rate.
- [ ] Inference latency with a documented measurement procedure.
- [ ] Memory usage where measurable.
- [ ] Trainable parameter count and percentage for LoRA.
- [ ] Hosted API token usage and cost where available.

### Phase 7 — Experiment Comparison — Not started

- [ ] Compare classical baselines, frozen Qwen, LoRA, and hosted Gemini Flash / Flash-Lite.
- [ ] Compare training-data fractions 10%, 25%, 50% and 100%.
- [ ] Keep the same fixed 400-message sample (seed 42) across models and runs.
- [ ] Compare LoRA ranks only through controlled experiments.
- [ ] Analyze failure cases and per-intent behavior.
- [ ] Document measured findings without assuming a winner.

### Phase 8 — Inference and API — Not started

- [ ] Reusable prediction interface; FastAPI endpoints; input validation.
- [ ] API tests and usage documentation.
- [ ] Model loading and error handling appropriate for serving.

### Phase 9 — UI and Deployment — Not started

- [ ] Gradio interface; Docker configuration.
- [ ] Hugging Face model repository; deployment.
- [ ] Test deployed inference and document actual runtime constraints.

### Phase 10 — Final Documentation — Not started

- [ ] Architecture, installation, data pipeline, training and deployment documentation.
- [ ] Evaluation report; experiment methodology and results.
- [ ] Model and dataset limitations; final README.

---

## 9. Important Engineering Rules

1. Keep the project modular and maintainable.
2. Prefer reusable Python modules over notebook-only implementations.
3. Use notebooks primarily for experimentation and visualization.
4. Use `uv` for dependency management.
5. Maintain Python 3.11 compatibility.
6. Add tests for important functionality.
7. Run Ruff and pytest before considering a coding task verified.
8. Do not commit datasets, model weights, checkpoints, secrets, or generated artifacts that should remain local.
9. Keep experiments reproducible through fixed random seeds and recorded configurations.
10. Preserve the official test set for final evaluation.
11. Do not install large training dependencies locally without a clear requirement.
12. Document important architectural and experimental decisions.
13. Do not mark a task complete until it has been implemented and verified by actual command output.
14. Do not invent metrics, results, file contents, commit hashes, or deployment status.
15. Do not change the approved comparison methodology without owner approval.
16. Preserve original Banking77 label strings unless a label mapping is explicitly designed, tested, and documented.
17. Keep real customer data and private financial information out of third-party model APIs; the hosted comparison uses public benchmark examples only.
18. **Compare predictions to labels by exact string match.** Do not lowercase, strip punctuation or otherwise normalize predictions or gold labels. `Refund_not_showing_up` and `reverted_card_payment?` would otherwise become impossible to score correctly. The approved external guide's evaluation code lowercases predictions; do not copy that step.

---

## 10. Instructions for the Next AI Agent

You are assisting with the development of `ipartzix/banking-intent-intelligence`.

### Before making changes

1. Read `docs/PROJECT_LOG.md` and `docs/AI_AGENT_INSTRUCTIONS.md`.
2. Inspect the actual repository structure and relevant source files.
3. Check `git status --short` before editing.
4. Continue from the latest verified task; do not repeat completed work.
5. Follow existing technical and experimental decisions unless a justified change is proposed and approved.
6. Explain the engineering purpose before implementation.
7. Provide exact commands for Pop!_OS, Python 3.11, `uv`, and Zed.
8. Work on one task at a time.

### Coding expectations

For every new module: explain its responsibility; inspect existing APIs before designing new interfaces; provide complete, maintainable code; explain important design decisions; include tests; provide exact execution and verification commands; state expected behavior without claiming commands succeeded before the owner supplies output; review actual test/lint/format output before moving on.

### Hardware constraints

The local machine has 8 GB RAM and no dedicated GPU. Keep local development lightweight. Use Kaggle or Colab for GPU-intensive training.

### Git expectations

Before editing, run `git status --short`. After a verified task: review the diff; check for secrets and unintended data/artifact files; run relevant checks; update the project log with actual outcomes; stage only intended files if the owner chooses to commit. Do not commit or push unless the owner explicitly asks or performs the action.

### Methodology reminders

- Use official Banking77 train/test files; do not re-download them without a specific reason.
- Do not modify or tune against the official test split.
- Create a stratified validation split from training data using a fixed, documented seed.
- Use the fixed 400-example test sample (seed 42) for the cross-model comparison; preserve sample IDs and order.
- Use 10%, 25%, 50% and 100% training-data fractions.
- Gemini prompt includes the 77 labels; Qwen inference prompt does not.
- Use exact-match label comparison (rule 18).
- Record model identifiers, configurations, predictions, metrics, costs, latency and hardware.
- Do not assume a model will win.

---

## 11. Session History

| Date | Work completed | Status |
|---|---|---|
| 25 Nov 2026 | Project direction and model comparison planning | Completed |
| 29 Nov 2026 | Selected final repository name and project direction | Completed |
| 30 Nov 2026 | GitHub repository and Python package foundation | Completed |
| 30 Nov 2026 | CLI, pytest, Ruff, Git ignore, and initial structure verification | Completed |
| 30 Nov 2026 | Package foundation committed and pushed | Completed |
| 1 Dec 2026 | Dataset validation implementation and checks | Completed |
| 1 Dec 2026 | Reusable local dataset loader and tests | Completed |
| 1 Dec 2026 | Class distribution analysis and tests | Completed |
| 1 Dec 2026 | Verification re-run (lint, format, 18 tests, validation, distribution) and log consolidation | Completed |
| 1 Dec 2026 | Stratified 90/10 validation split implementation and tests | Completed |

### Session — 2026-12-01: Dataset validation

**Phase:** Phase 1 — Dataset Engineering
**Objective:** Implement and verify Banking77 dataset validation using the existing official CSV files.

**Completed:** validation checks for readability, required columns, 77 categories per split, missing values, duplicate rows/messages, train/test category consistency and exact text overlap; original label strings preserved; nine validation tests added.

**Files:** `src/banking_intent/data/validation.py`, `tests/test_data_validation.py`

**Commands reported as executed:**

```bash
uv run ruff format .
uv run ruff format --check .
uv run ruff check .
uv run pytest -v
uv run python -m banking_intent.data.validation
git diff --check
git status --short
```

**Verification reported:** formatting passed; Ruff passed; 10 tests passed at that stage; validation 18 passed, 0 failed, 2 warnings; Git whitespace check passed.

**Issues:** Ruff formatting initially failed and was corrected with `uv run ruff format .`. Two unusual label strings were reported and preserved.

**Decisions:** use existing CSVs; do not modify the official test split; defer label normalization (later resolved: labels preserved, see Section 4).

**Git:** No Phase 1 commit or push was reported.

### Session — 2026-12-01: Local dataset loader

**Phase:** Phase 1 — Dataset Engineering
**Objective:** Implement a reusable local Banking77 dataset loader.

**Completed:** reusable loader for train and test CSVs; reused the existing CSV parsing; tests for successful loading, missing train file, missing test file, and source files not being modified.

**Files:** `src/banking_intent/data/loader.py`, `tests/test_data_loader.py`

**Verification reported:** Ruff lint and formatting passed; 14 tests passed; loaded 10,003 train and 3,080 test rows with 77 categories each; `git diff --check` passed.

**Dependencies:** none added. **Git:** no commit or push reported. **Issues:** none.

### Session — 2026-12-01: Class distribution analysis

**Phase:** Phase 1 — Dataset Engineering
**Objective:** Implement and verify Banking77 class distribution analysis.

**Completed:** per-class frequencies for train and test; min, max, mean, median and imbalance ratio; four distribution tests.

**Files:** `src/banking_intent/data/distribution.py`, `tests/test_data_distribution.py`

**Commands reported as executed:**

```bash
uv run ruff format src/banking_intent/data/distribution.py tests/test_data_distribution.py
uv run ruff check .
uv run ruff format --check .
uv run pytest -v
uv run python -m banking_intent.data.distribution
```

**Verification reported:** Ruff lint passed; 21 files already formatted (earlier run reported 20); 18 tests passed in 0.10 s; the distribution table was reviewed in full and matches the recorded figures.

**Findings:** `Refund_not_showing_up` (162 train) and `reverted_card_payment?` (161 train) confirmed as real classes with normal counts. Test split is exactly 40 per class.

**Decision:** do not rebalance or alter the dataset; preserve the official test split.

**Git (as of the owner's last `git status`, 07:38 local):** `distribution.py`, `loader.py`, `validation.py` and their three test files show as untracked; no commit of them was reported. `docs/PROJECT_LOG.md` and `docs/AI_AGENT_INSTRUCTIONS.md` no longer appeared as modified/untracked at that point. The commit that included them has not been confirmed.

### Session — 2026-12-01: Stratified validation split

**Phase:** Phase 1 — Dataset Engineering

**Objective:** Create a reproducible stratified training/validation split without modifying the official test dataset.

**Completed:** Implemented a 90/10 stratified split using random seed 42. The split contains 9,002 training rows and 1,001 validation rows, covering all 77 intent classes. Added tests for reproducibility, stratification, row accounting, disjointness, input preservation, and invalid inputs.

**Files:** `src/banking_intent/data/splitting.py`, `tests/test_data_splitting.py`

**Verification reported:** Ruff lint passed; 22 files already formatted; 31 tests passed. Integration checks confirmed zero training/validation overlap and an unchanged official test file.

**Decision:** Use largest-remainder allocation to obtain exactly 1,001 validation rows while retaining every category in both subsets. Keep the official test split untouched.

---


## 12. Current Handoff — Next Single Task

**Current phase:** Phase 1 — Dataset Engineering.

**Completed:** Dataset loading, validation, class distribution analysis, and reproducible stratified validation splitting.

**Next task:** Document the Banking77 dataset pipeline.

### Established methodology

- Official Banking77 training and test CSV files.
- Stratified 90/10 training-validation split.
- Random seed: 42.
- Stratification column: `category`.
- Validation split created exclusively from official training data.
- Official test data remains untouched.

### Implementation status

- Training subset: 9,002 messages.
- Validation subset: 1,001 messages.
- All 77 categories represented in both subsets.
- 31 tests passed.
- Ruff lint and formatting checks passed.

### Next task requirements

1. Document the responsibilities of `loader.py`, `validation.py`, `distribution.py`, and `splitting.py`.
2. Explain how to execute the dataset pipeline.
3. Document validation checks and expected dataset properties.
4. Document the 90/10 stratified split and seed 42.
5. Explain why the official test dataset must remain untouched.
6. Verify documentation commands against the actual implementation.

Do not begin classical ML baseline implementation until Phase 1 is complete.

---

## 13. Future Session Update Template

Append one entry after each meaningful task has been implemented and verified.

### Session — YYYY-MM-DD

**Phase:**
**Objective:**

#### Completed

- [ ] List verified work only.

#### Files created or modified

- List exact paths.

#### Commands executed

```bash
# Record commands actually run.
```

#### Verification

- Tests:
- Ruff lint:
- Formatting:
- Other checks:

#### Dataset / experiment findings

- Record measured results only, when applicable.

#### Git

- Commit:
- Push status:

#### Issues encountered

- Record issues and their resolution.

#### Decisions made

- Record approved decisions and rationale.

#### Next task

- Exactly one next task.

#### Current project status

- State the verified phase and remaining work.
