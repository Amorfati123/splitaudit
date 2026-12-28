import numpy as np
import pandas as pd
import pytest

from splitaudit import (
    SplitAuditGroupKFold,
    SplitAuditGroupTimeSeriesSplit,
    SplitAuditKFold,
    SplitAuditStratifiedKFold,
    SplitAuditTimeSeriesSplit,
    audit,
    audit_cv,
    k_fold,
    repeated_k_fold,
    repeated_split,
    split,
)


def _make_gapped_df(n: int = 100) -> pd.DataFrame:
    df = pd.DataFrame({
        "x": np.arange(n, dtype=float),
        "y": [0, 1, 2, 3] * (n // 4),
        "group_id": [f"g{i // 4}" for i in range(n)],
        "timestamp": pd.date_range("2024-01-01", periods=n, freq="D"),
    })
    return df[df["x"] % 3 != 0]


def _make_string_index_df() -> pd.DataFrame:
    base = _make_gapped_df().copy()
    base.index = pd.Index([f"row_{i}" for i in range(len(base))])
    return base


def _make_duplicate_index_df() -> pd.DataFrame:
    base = _make_gapped_df().copy()
    base.index = pd.Index([i % 5 for i in range(len(base))])
    return base


def _assert_valid_positions(indices_list, n: int, expect_full_cover: bool = True) -> None:
    seen = []
    for idx in indices_list:
        assert idx.dtype.kind in ("i", "u")
        if len(idx) > 0:
            assert int(idx.min()) >= 0
            assert int(idx.max()) < n
        seen.append(idx)
    combined = np.concatenate(seen) if seen else np.array([], dtype=int)
    assert len(np.unique(combined)) == len(combined)
    if expect_full_cover:
        assert len(combined) == n
        assert set(combined.tolist()) == set(range(n))


def test_issue_18_reproduction():
    df = pd.DataFrame({"x": range(100), "y": [0, 1, 2, 3] * 25})
    df = df[df.x % 3 != 0]

    sr = split(df, "y", stratify=True)
    _assert_valid_positions([sr.train_idx, sr.val_idx, sr.test_idx], len(df))

    cv = k_fold(df, "y", k=5, strategy="stratified")
    assert max(int(f.val_idx.max()) for f in cv.folds) < len(df)
    for f in cv.folds:
        _assert_valid_positions([f.train_idx, f.val_idx], len(df))


@pytest.mark.parametrize(
    "df_factory",
    [_make_gapped_df, _make_string_index_df, _make_duplicate_index_df],
    ids=["gapped_int", "string_index", "duplicate_index"],
)
@pytest.mark.parametrize(
    "kwargs",
    [
        {"strategy": "random", "stratify": True},
        {"strategy": "random", "stratify": False},
        {"strategy": "group", "groups": "group_id", "balance_by": "groups"},
        {"strategy": "group", "groups": "group_id", "balance_by": "rows"},
        {"strategy": "group", "groups": "group_id", "stratify": True},
        {"strategy": "time", "time_col": "timestamp", "gap": 1},
        {"strategy": "group_time", "groups": "group_id", "time_col": "timestamp", "gap": 1},
    ],
    ids=[
        "random_stratified",
        "random_unstratified",
        "group_by_groups",
        "group_by_rows",
        "group_stratified",
        "time_gap",
        "group_time_gap",
    ],
)
def test_all_split_strategies_non_default_index(df_factory, kwargs):
    df = df_factory()
    expect_full = kwargs.get("gap", 0) == 0

    sr = split(df, target="y", seed=42, **kwargs)
    _assert_valid_positions(
        [sr.train_idx, sr.val_idx, sr.test_idx], len(df), expect_full_cover=expect_full
    )

    ref = split(df.reset_index(drop=True), target="y", seed=42, **kwargs)
    assert np.array_equal(sr.train_idx, ref.train_idx)
    assert np.array_equal(sr.val_idx, ref.val_idx)
    assert np.array_equal(sr.test_idx, ref.test_idx)

    # Positional indexing and audit must both succeed cleanly.
    _ = df.iloc[sr.train_idx]
    _ = df.iloc[sr.val_idx]
    _ = df.iloc[sr.test_idx]
    report = audit(
        df,
        sr,
        target="y",
        groups=kwargs.get("groups"),
        time_col=kwargs.get("time_col"),
    )
    assert report is not None


@pytest.mark.parametrize(
    "df_factory",
    [_make_gapped_df, _make_string_index_df, _make_duplicate_index_df],
    ids=["gapped_int", "string_index", "duplicate_index"],
)
@pytest.mark.parametrize(
    "kwargs",
    [
        {"strategy": "basic"},
        {"strategy": "stratified"},
        {"strategy": "group", "groups": "group_id"},
        {"strategy": "time", "time_col": "timestamp", "gap": 1},
        {"strategy": "group_time", "groups": "group_id", "time_col": "timestamp", "gap": 1},
    ],
    ids=["basic", "stratified", "group", "time_gap", "group_time_gap"],
)
def test_all_k_fold_strategies_non_default_index(df_factory, kwargs):
    df = df_factory()
    is_forward_chaining = kwargs["strategy"] in ("time", "group_time")

    cv = k_fold(df, target="y", k=4, seed=42, **kwargs)
    ref = k_fold(df.reset_index(drop=True), target="y", k=4, seed=42, **kwargs)

    for fold, ref_fold in zip(cv.folds, ref.folds):
        _assert_valid_positions(
            [fold.train_idx, fold.val_idx],
            len(df),
            expect_full_cover=not is_forward_chaining,
        )
        assert np.array_equal(fold.train_idx, ref_fold.train_idx)
        assert np.array_equal(fold.val_idx, ref_fold.val_idx)
        _ = df.iloc[fold.train_idx]
        _ = df.iloc[fold.val_idx]

    reports = audit_cv(
        df,
        cv,
        target="y",
        groups=kwargs.get("groups"),
        time_col=kwargs.get("time_col"),
    )
    assert len(reports) == 4


def test_stratified_non_default_index_with_nan_target():
    df = pd.DataFrame({
        "x": range(60),
        "y": [0.0, 1.0, np.nan] * 20,
    })
    df = df[df["x"] % 2 == 1]  # 30 rows, odd gapped index

    sr = split(df, "y", stratify=True, seed=7)
    _assert_valid_positions([sr.train_idx, sr.val_idx, sr.test_idx], len(df))
    for idx in (sr.train_idx, sr.val_idx, sr.test_idx):
        assert df["y"].iloc[idx].isna().sum() >= 1

    cv = k_fold(df, "y", k=3, strategy="stratified", seed=7)
    for fold in cv.folds:
        _assert_valid_positions([fold.train_idx, fold.val_idx], len(df))
        assert df["y"].iloc[fold.val_idx].isna().sum() >= 1


def test_compat_splitters_and_repeated_non_default_index():
    df = _make_string_index_df()
    n = len(df)

    for splitter in (
        SplitAuditKFold(n_splits=4, seed=42),
        SplitAuditStratifiedKFold(n_splits=4, seed=42),
        SplitAuditGroupKFold(n_splits=4, seed=42),
    ):
        for tr, va in splitter.split(df, df["y"], df["group_id"]):
            _assert_valid_positions([tr, va], n)

    for ts_splitter in (
        SplitAuditTimeSeriesSplit(n_splits=4, time_col="timestamp"),
        SplitAuditGroupTimeSeriesSplit(n_splits=4, time_col="timestamp", groups_col="group_id"),
    ):
        for tr, va in ts_splitter.split(df, df["y"], df["group_id"]):
            _assert_valid_positions([tr, va], n, expect_full_cover=False)

    rep_s = repeated_split(df, "y", n_repeats=3, stratify=True, seed=10)
    assert len(rep_s["results"]) == 3
    for r in rep_s["results"]:
        _assert_valid_positions([r.train_idx, r.val_idx, r.test_idx], n)

    rep_cv = repeated_k_fold(df, "y", n_repeats=3, k=4, strategy="stratified", seed=10)
    assert len(rep_cv["results"]) == 3
    for cv in rep_cv["results"]:
        for f in cv.folds:
            _assert_valid_positions([f.train_idx, f.val_idx], n)


@pytest.mark.parametrize(
    "index_kind",
    ["gapped_int", "string"],
)
def test_audit_duplicates_and_near_duplicates_non_default_index(index_kind):
    df = pd.DataFrame({
        "f1": [1.0, 2.0, 3.0, 1.0, 2.005, 5.0, 6.0, 7.0, 8.0, 9.0],
        "y": [0, 1, 0, 0, 1, 0, 1, 0, 1, 0],
    })
    if index_kind == "gapped_int":
        # Non-contiguous index labels exceeding len(df).
        df.index = pd.Index([10, 20, 30, 40, 50, 60, 70, 80, 90, 100])
    else:
        df.index = pd.Index([f"id_{i}" for i in range(len(df))])

    from splitaudit import SplitResult

    # Position 0 and 3 are exact duplicates across train and val;
    # Position 1 and 4 are near-duplicates (f1=2.0 vs 2.005) across train and test.
    sr = SplitResult(
        train_idx=np.array([0, 1, 5, 6, 7, 8], dtype=int),
        val_idx=np.array([2, 3], dtype=int),
        test_idx=np.array([4, 9], dtype=int),
    )
    report = audit(
        df,
        sr,
        target="y",
        near_duplicate_columns=["f1"],
        near_duplicate_tolerance=0.01,
    )
    by_id = {f.id: f for f in report.findings}
    assert by_id["duplicate_rows"].severity == "error"
    assert [0, 3] == by_id["duplicate_rows"].evidence["examples"][0]["indices"]
    assert by_id["near_duplicates"].severity == "warn"
    pairs = {
        (ex["index"], ex["closest_train_index"])
        for ex in by_id["near_duplicates"].evidence["examples"]
    }
    assert (3, 0) in pairs
    assert (4, 1) in pairs
