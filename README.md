# splitaudit

[![CI](https://github.com/Amorfati123/splitaudit/actions/workflows/ci.yml/badge.svg)](https://github.com/Amorfati123/splitaudit/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

splitaudit makes train/validation/test splits and k-fold cross-validation for tabular data, and then checks the result for data leakage. It is aimed at data where rows are not independent: several visits from the same patient, several recordings from the same participant, records ordered in time.

A split can look fine and still leak. The same patient can end up in train and test, an identical row can appear on both sides, or training data can come from after the test period. Models evaluated on splits like these look better than they really are. splitaudit lets you write the split and the check in the same few lines, and the check works on any split, including ones made with scikit-learn.

It depends only on numpy and pandas.

> splitaudit was called `splitsmith` until December 2026. The name on PyPI belongs to an unrelated project, so the package was renamed.

## Install

```bash
pip install git+https://github.com/Amorfati123/splitaudit.git
```

For development:

```bash
git clone https://github.com/Amorfati123/splitaudit.git
cd splitaudit
pip install -e ".[dev]"
python -m pytest
```

Python 3.10 or newer is required.

## Quick start

```python
import numpy as np
import pandas as pd
from splitaudit import split, audit

# 100 patients with 5 visits each
rng = np.random.default_rng(0)
df = pd.DataFrame({
    "patient_id": np.repeat(np.arange(100), 5),
    "visit_date": pd.Timestamp("2022-01-01") + pd.to_timedelta(rng.integers(0, 700, 500), unit="D"),
    "age": np.repeat(rng.integers(30, 90, 100), 5),
    "lab_value": rng.normal(size=500),
    "outcome": rng.integers(0, 2, 500),
})

# a random split puts the same patient in train and test
naive = split(df, target="outcome", strategy="random", seed=42)
print(audit(df, naive, "outcome", groups="patient_id"))
# LeakageReport(3 error, 0 warn, 2 info)

# splitting by patient fixes it
by_patient = split(df, target="outcome", strategy="group", groups="patient_id", seed=42)
report = audit(df, by_patient, "outcome", groups="patient_id")
print(report.ok)   # True
```

`split()` returns a `SplitResult` with `train_idx`, `val_idx` and `test_idx` (row positions) and a `metadata` dict that records the strategy, sizes, seed, package versions and a hash of the input data. `audit()` returns a `LeakageReport` made of `Finding` objects, each with a severity (`error`, `warn` or `info`) and an evidence dict you can inspect or export.

## Splitting

| Strategy | What it does |
|---|---|
| `random` | Shuffled split, stratified on the target by default for categorical targets |
| `group` | No group (patient, user, site) appears in more than one split. `stratify=True` keeps class balance across groups, `balance_by="rows"` matches the row ratios when group sizes vary |
| `time` | Chronological split, with an optional `gap` of rows dropped between splits |
| `group_time` | Groups ordered by their latest timestamp, so later groups go to test |

```python
split(df, "outcome", strategy="time", time_col="visit_date", gap=10)
split(df, "outcome", strategy="group", groups="patient_id", stratify=True)
```

Cross-validation follows the same pattern:

```python
from splitaudit import k_fold, audit_cv, audit_cv_summary

cv = k_fold(df, "outcome", k=5, strategy="group", groups="patient_id")
reports = audit_cv(df, cv, "outcome", groups="patient_id")
print(audit_cv_summary(reports)["all_ok"])
```

CV strategies are `basic`, `stratified`, `group`, `time` (forward chaining) and `group_time`.

`repeated_split()` and `repeated_k_fold()` rerun a strategy over several seeds and summarize how much the splits vary. `optimize_split()` searches for an assignment that balances several goals at once (class balance, row ratios, time order, covariate shift) while keeping groups intact.

## Leakage checks

| Check | Turn on with | Flags |
|---|---|---|
| Index overlap | always on | the same row in two splits |
| Duplicate rows | always on | identical rows across splits (error) or within a split (warn) |
| Group leakage | `groups="col"` | the same entity in two splits |
| Hierarchical leakage | `groups=["site", "patient", "visit"]` | leakage at any level of a nested grouping |
| Time leakage | `time_col="col"` | training rows dated after validation or test rows |
| Near duplicates | `near_duplicate_columns=[...]`, `near_duplicate_tolerance=` | numeric rows that are nearly identical across splits |
| Label and feature drift | `check_drift=True` | class balance or feature distributions (PSI) that differ between splits |
| Feature leakage | `check_feature_leakage=True` | features suspiciously correlated with the target |
| Similarity leakage | `check_similarity_leakage(split, embeddings)` | close neighbours across splits in an embedding space |

`compute_score(report)` turns a report into a 0 to 1 score with a letter grade, which is handy for comparing configurations. `check_feasibility()` tells you before splitting whether your settings can be met at all (enough groups, enough samples per class, room for the gap). `diagnose()` runs the feasibility check, the split, the audit and the score in one call.

## Using it with scikit-learn

The audit accepts any index arrays, so you can check splits made elsewhere:

```python
from sklearn.model_selection import train_test_split
from splitaudit import SplitResult

train, test = train_test_split(np.arange(len(df)), test_size=0.2, random_state=0)
train, val = train_test_split(train, test_size=0.2, random_state=0)
print(audit(df, SplitResult(train, val, test), "outcome", groups="patient_id"))
```

The splitters in `splitaudit.compat` (`SplitAuditKFold`, `SplitAuditStratifiedKFold`, `SplitAuditGroupKFold`, `SplitAuditTimeSeriesSplit`, `SplitAuditGroupTimeSeriesSplit`) can be passed as `cv=` to `cross_val_score`, `GridSearchCV` and the rest.

## Reports and CI

```python
from splitaudit import report_to_json, report_to_html

report_to_json(report, path="audit.json")
report_to_html(report, path="audit.html")
```

From the command line, the exit code is 0 when the split is clean, 1 when leakage is found and 2 on errors, so it can gate a CI job:

```bash
python -m splitaudit audit data.csv --target outcome --strategy group --groups patient_id
python -m splitaudit audit-cv data.csv --target outcome --k 5 --strategy group --groups patient_id
```

## Getting help and contributing

Questions and bug reports go to the [issue tracker](https://github.com/Amorfati123/splitaudit/issues). See [SUPPORT.md](SUPPORT.md) for what to include, [CONTRIBUTING.md](CONTRIBUTING.md) for how to work on the code, and [GOVERNANCE.md](GOVERNANCE.md) for how the project is run. Changes between versions are listed in [CHANGELOG.md](CHANGELOG.md).

## Citing

If splitaudit helps your research, please cite it using the metadata in [CITATION.cff](CITATION.cff).

## License

MIT, see [LICENSE](LICENSE).
