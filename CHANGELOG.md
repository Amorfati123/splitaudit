# Changelog

All notable changes to this project are listed here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project uses
[semantic versioning](https://semver.org/). Before 1.0.0, minor versions may
include breaking changes.

## [Unreleased]

### Changed
- Renamed the package from `splitsmith` to `splitaudit`. The name `splitsmith`
  on PyPI belongs to an unrelated project. Imports change from
  `import splitsmith` to `import splitaudit`, the CLI is now
  `python -m splitaudit`, and the scikit-learn splitters are now
  `SplitAuditKFold`, `SplitAuditStratifiedKFold`, `SplitAuditGroupKFold`,
  `SplitAuditTimeSeriesSplit` and `SplitAuditGroupTimeSeriesSplit`.
- Reproducibility metadata key `splitsmith_version` is now `splitaudit_version`.
- The version is now read from `splitaudit/_version.py` only.
- Project metadata now uses an SPDX license string.
- Requires Python 3.10 or newer. Python 3.9 reached end of life in October 2025
  and is no longer available on GitHub's current Ubuntu runners. CI now covers
  Python 3.10 to 3.14 on Linux and Windows.

### Added
- `optimize_split()`: searches for a split that balances class balance, row
  ratios, time order and covariate shift while keeping groups intact.
- `compute_score()` and `LeakageScore`: a 0 to 1 summary score and letter grade
  for an audit report.
- `check_similarity_leakage()`, `similarity_split()` and
  `cosine_similarity_matrix()` for leakage between close neighbours in an
  embedding space.
- `check_feasibility()` and `FeasibilityReport`: checks a configuration before
  splitting.
- `diagnose()` and `DiagnosticReport`: feasibility, split, audit and score in
  one call.
- Audit checks for near-duplicate rows, hierarchical group leakage, label and
  feature drift (PSI) and feature leakage.
- scikit-learn compatible splitter classes in `splitaudit.compat`.
- `repeated_split()` and `repeated_k_fold()` with stability summaries.
- Reproducibility metadata (package versions, data and schema hashes,
  parameters, timestamp) on every split and CV result.
- `min_samples_per_class` guard for stratified splits.
- CHANGELOG, SUPPORT and GOVERNANCE files, issue and pull request templates.

### Removed
- Empty `PROJECT_PLAN.md`.

### Fixed
- Splits, CV folds and audits now work on DataFrames whose index is not
  0..n-1, for example after filtering rows. Before, stratified `split()`
  raised an IndexError, stratified `k_fold()` returned row positions outside
  the frame, and the duplicate and near-duplicate checks silently found
  nothing. Every public entry point now works on row positions, and the
  caller's DataFrame is left unchanged.
- `diagnose()` now audits for time leakage whenever `time_col` is given.
  Before, the time check only ran for the `time` and `group_time` strategies,
  so a random split of time-ordered data got a clean grade (#23).
- HTML reports now escape finding text, evidence and the page title. Values
  taken from the data, such as group names, were written into the page as
  markup (#22).
- The near-duplicate check now finds every pair of rows within tolerance.
  Before, values were rounded to a grid, so 1.04 and 1.06 at tolerance 0.1
  landed in different cells and were missed, while rows far apart could share
  a cell. Two rows now match when every checked column differs by at most
  `near_duplicate_tolerance`. Test rows are also compared with validation rows,
  rows with missing values are skipped, and a negative tolerance raises an
  error. The finding's `count` is now the number of validation and test rows
  with a match, and its evidence lists `examples` with `index`, `split`,
  `match_index`, `match_split` and `distance` (#21).

## [0.3.0] - 2026-03-12

### Added
- Audit handles columns holding arrays, lists or dicts, controlled by
  `unhashable_policy` (`serialize`, `skip` or `error`).
- `ignore_columns` and `duplicate_subset` to choose which columns the duplicate
  check uses.
- Stratified group splitting (`strategy="group", stratify=True`).
- `gap` and `embargo` for time and group-time splits and CV.
- `balance_by="rows"` for group splits with uneven group sizes.

## [0.2.0] - 2026-03-04

### Added
- CITATION.cff, CONTRIBUTING.md, CODE_OF_CONDUCT.md and issue templates.
- Draft paper and a workflow that builds it.

## [0.1.0] - 2026-03-01

### Added
- `split()` with `random`, `group`, `time` and `group_time` strategies.
- `k_fold()` with `basic`, `stratified`, `group`, `time` and `group_time`
  strategies.
- `audit()` and `audit_cv()` checking index overlap, duplicate rows, group
  leakage and time leakage.
- JSON and HTML export of splits and reports.
- Command line interface with CI friendly exit codes.
- Packaging, type information (`py.typed`) and CI on Linux and Windows.
- Python 3.9 support.

[Unreleased]: https://github.com/Amorfati123/splitaudit/compare/v0.3.0...HEAD
[0.3.0]: https://github.com/Amorfati123/splitaudit/compare/v0.2.0...v0.3.0
[0.2.0]: https://github.com/Amorfati123/splitaudit/compare/v0.1.0...v0.2.0
[0.1.0]: https://github.com/Amorfati123/splitaudit/releases/tag/v0.1.0
