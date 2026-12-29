"""Splits and audits must work on frames whose index is not 0..n-1.

Filtering rows, sorting or setting an ID column as the index all leave labels
that differ from row positions. Results are row positions, so they have to be
the same as for the same frame with a fresh 0..n-1 index.
"""

import numpy as np
import pandas as pd
import pytest

from splitaudit import (
    SplitResult,
    SplitAuditGroupKFold,
    SplitAuditKFold,
    SplitAuditStratifiedKFold,
    SplitAuditTimeSeriesSplit,
    audit,
    audit_cv,
    k_fold,
    optimize_split,
    similarity_split,
    split,
)
from splitaudit._utils import as_positional


def _base_df(n=240, seed=0):
    rng = np.random.default_rng(seed)
    return pd.DataFrame({
        "pid": np.repeat(np.arange(n // 6), 6),
        "t": pd.Timestamp("2024-01-01") + pd.to_timedelta(np.arange(n), unit="D"),
        "x": rng.normal(size=n),
        "y": rng.integers(0, 3, n),
    })


def _gapped(df):
    # keeps 2 of every 3 rows, like a filter would
    return df[np.arange(len(df)) % 3 != 0]


def _shuffled_labels(df):
    out = df.copy()
    out.index = np.random.default_rng(1).permutation(len(df)) + 1000
    return out


def _string_labels(df):
    out = df.copy()
    out.index = [f"row{i}" for i in range(len(df))]
    return out


def _duplicate_labels(df):
    out = df.copy()
    out.index = np.zeros(len(df), dtype=int)
    return out


REINDEXERS = [_gapped, _shuffled_labels, _string_labels, _duplicate_labels]

SPLIT_CASES = [
    dict(strategy="random", stratify=True),
    dict(strategy="random", stratify=False),
    dict(strategy="group", groups="pid"),
    dict(strategy="group", groups="pid", stratify=True),
    dict(strategy="group", groups="pid", balance_by="rows"),
    dict(strategy="time", time_col="t"),
    dict(strategy="group_time", groups="pid", time_col="t"),
]

CV_CASES = [
    dict(strategy="basic"),
    dict(strategy="stratified"),
    dict(strategy="group", groups="pid"),
    dict(strategy="time", time_col="t"),
    dict(strategy="group_time", groups="pid", time_col="t"),
]


def _all_idx(r):
    return np.concatenate([r.train_idx, r.val_idx, r.test_idx])


@pytest.mark.parametrize("reindex", REINDEXERS)
@pytest.mark.parametrize("kwargs", SPLIT_CASES)
def test_split_matches_fresh_index(reindex, kwargs):
    df = reindex(_base_df())
    fresh = df.reset_index(drop=True)
    r = split(df, "y", seed=3, **kwargs)
    ref = split(fresh, "y", seed=3, **kwargs)

    idx = _all_idx(r)
    assert idx.min() >= 0 and idx.max() < len(df)
    assert len(np.unique(idx)) == len(idx) == len(df)
    np.testing.assert_array_equal(r.train_idx, ref.train_idx)
    np.testing.assert_array_equal(r.val_idx, ref.val_idx)
    np.testing.assert_array_equal(r.test_idx, ref.test_idx)


@pytest.mark.parametrize("reindex", REINDEXERS)
@pytest.mark.parametrize("kwargs", CV_CASES)
def test_k_fold_matches_fresh_index(reindex, kwargs):
    df = reindex(_base_df())
    fresh = df.reset_index(drop=True)
    cv = k_fold(df, "y", k=4, seed=3, **kwargs)
    ref = k_fold(fresh, "y", k=4, seed=3, **kwargs)
    for fold, ref_fold in zip(cv.folds, ref.folds):
        assert fold.val_idx.max() < len(df)
        assert fold.train_idx.max() < len(df)
        np.testing.assert_array_equal(fold.train_idx, ref_fold.train_idx)
        np.testing.assert_array_equal(fold.val_idx, ref_fold.val_idx)


@pytest.mark.parametrize("reindex", REINDEXERS)
def test_split_rows_are_the_rows_selected(reindex):
    # row positions must point at the same rows the split looked at
    df = reindex(_base_df())
    r = split(df, "y", strategy="group", groups="pid", seed=0)
    train_groups = set(df.iloc[r.train_idx]["pid"])
    test_groups = set(df.iloc[r.test_idx]["pid"])
    assert train_groups.isdisjoint(test_groups)


def test_caller_frame_is_not_changed():
    df = _shuffled_labels(_base_df())
    before = df.index.copy()
    split(df, "y", strategy="group", groups="pid")
    k_fold(df, "y", k=3, strategy="stratified")
    assert df.index.equals(before)


class TestAuditWithCustomIndex:
    def _df(self):
        df = pd.DataFrame(
            {"x": [1.0, 2, 3, 4, 5, 6], "y": [0, 1, 0, 1, 0, 1]},
            index=[10, 11, 12, 13, 14, 15],
        )
        df.iloc[3] = df.iloc[0].values  # row 0 (train) and row 3 (val) identical
        return df

    def _sr(self):
        return SplitResult(np.array([0, 1]), np.array([2, 3]), np.array([4, 5]))

    def test_cross_split_duplicate_found(self):
        report = audit(self._df(), self._sr(), "y")
        errors = [f for f in report.findings
                  if f.id == "duplicate_rows" and f.severity == "error"]
        assert len(errors) == 1
        assert errors[0].evidence["examples"][0]["indices"] == [0, 3]

    def test_same_result_as_fresh_index(self):
        df = self._df()
        a = audit(df, self._sr(), "y")
        b = audit(df.reset_index(drop=True), self._sr(), "y")
        assert [(f.id, f.severity) for f in a.findings] == [(f.id, f.severity) for f in b.findings]

    def test_near_duplicates_found(self):
        df = pd.DataFrame(
            {"x": [1.0, 5.0, 1.0, 9.0, 13.0, 17.0], "y": [0, 1, 0, 1, 0, 1]},
            index=list("abcdef"),
        )
        report = audit(df, self._sr(), "y",
                       near_duplicate_columns=["x"], near_duplicate_tolerance=0.5)
        warns = [f for f in report.findings
                 if f.id == "near_duplicates" and f.severity == "warn"]
        assert len(warns) == 1

    def test_audit_cv_on_gapped_frame(self):
        df = _gapped(_base_df())
        cv = k_fold(df, "y", k=4, strategy="group", groups="pid")
        reports = audit_cv(df, cv, "y", groups="pid")
        assert all(r.ok for r in reports)


@pytest.mark.parametrize("reindex", REINDEXERS)
def test_optimize_split_positions(reindex):
    df = reindex(_base_df(n=120))
    r = optimize_split(df, "y", groups="pid", max_iterations=50)
    idx = _all_idx(r)
    assert idx.max() < len(df) and len(np.unique(idx)) == len(df)


@pytest.mark.parametrize("reindex", REINDEXERS)
def test_similarity_split_positions(reindex):
    df = reindex(_base_df(n=120))
    emb = np.random.default_rng(0).normal(size=(len(df), 4))
    r = similarity_split(df, "y", emb, max_iterations=20)
    idx = _all_idx(r)
    assert idx.max() < len(df) and len(np.unique(idx)) == len(df)


@pytest.mark.parametrize("splitter", [
    SplitAuditKFold(n_splits=4),
    SplitAuditStratifiedKFold(n_splits=4),
    SplitAuditGroupKFold(n_splits=4),
    SplitAuditTimeSeriesSplit(n_splits=4, time_col="t"),
])
def test_compat_splitters_return_positions(splitter):
    df = _shuffled_labels(_base_df())
    X = df[["x", "t"]]
    for train_idx, val_idx in splitter.split(X, df["y"], groups=df["pid"]):
        assert train_idx.max() < len(df) and val_idx.max() < len(df)


def test_as_positional_does_not_copy_a_clean_frame():
    df = _base_df()
    assert as_positional(df) is df


def test_as_positional_resets_other_indexes():
    df = _gapped(_base_df())
    out = as_positional(df)
    assert out.index.equals(pd.RangeIndex(len(df)))
    assert out is not df
