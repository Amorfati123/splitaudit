"""Tests for near-duplicate detection in audit."""

import numpy as np
import pandas as pd
import pytest

from splitaudit import SplitResult, audit


def _make_result(train, val, test):
    return SplitResult(
        train_idx=np.array(train, dtype=int),
        val_idx=np.array(val, dtype=int),
        test_idx=np.array(test, dtype=int),
    )


class TestNearDuplicates:
    def test_exact_copies_found(self):
        """Rows identical on checked columns should be caught even at tolerance=0."""
        df = pd.DataFrame({
            "f1": [1.0, 2.0, 1.0, 3.0, 4.0, 5.0],
            "f2": [10.0, 20.0, 10.0, 30.0, 40.0, 50.0],
            "target": [0, 1, 0, 1, 0, 1],
        })
        sr = _make_result([0, 1], [2, 3], [4, 5])
        report = audit(
            df, sr, "target",
            near_duplicate_columns=["f1", "f2"],
            near_duplicate_tolerance=0.0,
        )
        findings = [f for f in report.findings if f.id == "near_duplicates"]
        warns = [f for f in findings if f.severity == "warn"]
        assert len(warns) == 1
        assert warns[0].evidence["count"] >= 1

    def test_within_tolerance_found(self):
        """Rows within tolerance should be flagged."""
        df = pd.DataFrame({
            "f1": [1.0, 2.0, 1.05, 3.0, 4.0, 5.0],
            "target": [0, 1, 0, 1, 0, 1],
        })
        sr = _make_result([0, 1], [2, 3], [4, 5])
        report = audit(
            df, sr, "target",
            near_duplicate_columns=["f1"],
            near_duplicate_tolerance=0.1,
        )
        warns = [f for f in report.findings if f.id == "near_duplicates" and f.severity == "warn"]
        assert len(warns) == 1

    def test_beyond_tolerance_clean(self):
        """Rows far apart should not be flagged."""
        df = pd.DataFrame({
            "f1": [1.0, 2.0, 5.0, 6.0, 9.0, 10.0],
            "target": [0, 1, 0, 1, 0, 1],
        })
        sr = _make_result([0, 1], [2, 3], [4, 5])
        report = audit(
            df, sr, "target",
            near_duplicate_columns=["f1"],
            near_duplicate_tolerance=0.01,
        )
        infos = [f for f in report.findings if f.id == "near_duplicates" and f.severity == "info"]
        assert len(infos) == 1

    def test_missing_column_raises(self):
        df = pd.DataFrame({"f1": [1, 2, 3, 4, 5, 6], "target": [0, 1] * 3})
        sr = _make_result([0, 1], [2, 3], [4, 5])
        with pytest.raises(ValueError, match="near_duplicate_columns"):
            audit(df, sr, "target",
                  near_duplicate_columns=["nonexistent"],
                  near_duplicate_tolerance=0.1)

    def test_non_numeric_columns_skipped(self):
        """Non-numeric near_duplicate_columns are skipped gracefully."""
        df = pd.DataFrame({
            "name": ["a", "b", "c", "d", "e", "f"],
            "target": [0, 1, 0, 1, 0, 1],
        })
        sr = _make_result([0, 1], [2, 3], [4, 5])
        report = audit(
            df, sr, "target",
            near_duplicate_columns=["name"],
            near_duplicate_tolerance=0.1,
        )
        findings = [f for f in report.findings if f.id == "near_duplicates"]
        assert len(findings) == 1
        assert findings[0].severity == "info"

    def test_not_triggered_when_columns_none(self):
        """Near-duplicate check only runs when columns are specified."""
        df = pd.DataFrame({"f1": [1, 2, 3, 4, 5, 6], "target": [0, 1] * 3})
        sr = _make_result([0, 1], [2, 3], [4, 5])
        report = audit(df, sr, "target")
        findings = [f for f in report.findings if f.id == "near_duplicates"]
        assert len(findings) == 0

    def test_evidence_has_distance(self):
        df = pd.DataFrame({
            "f1": [1.0, 2.0, 1.0, 3.0, 4.0, 5.0],
            "target": [0, 1, 0, 1, 0, 1],
        })
        sr = _make_result([0, 1], [2, 3], [4, 5])
        report = audit(
            df, sr, "target",
            near_duplicate_columns=["f1"],
            near_duplicate_tolerance=0.0,
        )
        warns = [f for f in report.findings if f.id == "near_duplicates" and f.severity == "warn"]
        if warns:
            examples = warns[0].evidence.get("examples", [])
            if examples and "distance" in examples[0]:
                assert isinstance(examples[0]["distance"], float)


class TestNearDuplicateMatching:
    """Rows match when every column is within tolerance (#21)."""

    def _sr(self):
        return _make_result([0, 1], [2, 3], [4, 5])

    def _warn(self, report):
        return next((f for f in report.findings
                     if f.id == "near_duplicates" and f.severity == "warn"), None)

    def test_pair_across_rounding_boundary(self):
        # 1.04 and 1.06 used to round into different buckets
        df = pd.DataFrame({"f": [1.04, 5.0, 1.06, 9.0, 13.0, 17.0], "y": [0, 1] * 3})
        w = self._warn(audit(df, self._sr(), "y", near_duplicate_columns=["f"],
                             near_duplicate_tolerance=0.1))
        assert w is not None and w.evidence["count"] == 1
        assert w.evidence["examples"][0] == {
            "index": 2, "split": "val", "match_index": 0,
            "match_split": "train", "distance": 0.02,
        }

    def test_tolerance_applies_to_each_column(self):
        # 0.08 apart in both columns: within 0.1 on each, so a match
        df = pd.DataFrame({"a": [0.0, 5.0, 0.08, 9.0, 13.0, 17.0],
                           "b": [0.0, 5.0, 0.08, 9.0, 13.0, 17.0], "y": [0, 1] * 3})
        w = self._warn(audit(df, self._sr(), "y", near_duplicate_columns=["a", "b"],
                             near_duplicate_tolerance=0.1))
        assert w is not None and w.evidence["examples"][0]["distance"] == pytest.approx(0.08)

    def test_one_column_too_far_is_not_a_match(self):
        df = pd.DataFrame({"a": [0.0, 5.0, 0.05, 9.0, 13.0, 17.0],
                           "b": [0.0, 5.0, 0.15, 9.0, 13.0, 17.0], "y": [0, 1] * 3})
        rep = audit(df, self._sr(), "y", near_duplicate_columns=["a", "b"],
                    near_duplicate_tolerance=0.1)
        assert self._warn(rep) is None

    def test_exactly_at_tolerance_counts(self):
        df = pd.DataFrame({"f": [0.0, 5.0, 0.125, 9.0, 13.0, 17.0], "y": [0, 1] * 3})
        w = self._warn(audit(df, self._sr(), "y", near_duplicate_columns=["f"],
                             near_duplicate_tolerance=0.125))
        assert w is not None

    def test_test_row_matched_against_validation(self):
        df = pd.DataFrame({"f": [0.0, 5.0, 9.0, 20.0, 9.01, 30.0], "y": [0, 1] * 3})
        w = self._warn(audit(df, self._sr(), "y", near_duplicate_columns=["f"],
                             near_duplicate_tolerance=0.1))
        assert w.evidence["by_pair"] == {"test-val": 1}
        assert w.evidence["examples"][0]["match_index"] == 2

    def test_rows_with_missing_values_are_skipped(self):
        df = pd.DataFrame({"f": [1.0, 5.0, np.nan, 9.0, 1.0, 17.0], "y": [0, 1] * 3})
        w = self._warn(audit(df, self._sr(), "y", near_duplicate_columns=["f"],
                             near_duplicate_tolerance=0.1))
        assert w.evidence["count"] == 1
        assert w.evidence["rows_skipped_missing"] == 1

    def test_exact_mode_treats_negative_zero_as_zero(self):
        df = pd.DataFrame({"f": [0.0, 5.0, -0.0, 9.0, 13.0, 17.0], "y": [0, 1] * 3})
        w = self._warn(audit(df, self._sr(), "y", near_duplicate_columns=["f"],
                             near_duplicate_tolerance=0.0))
        assert w is not None and w.evidence["count"] == 1

    def test_negative_tolerance_raises(self):
        df = pd.DataFrame({"f": [1.0, 2, 3, 4, 5, 6], "y": [0, 1] * 3})
        with pytest.raises(ValueError, match="tolerance"):
            audit(df, self._sr(), "y", near_duplicate_columns=["f"],
                  near_duplicate_tolerance=-0.1)

    @pytest.mark.parametrize("seed", range(5))
    def test_matches_brute_force(self, seed):
        rng = np.random.default_rng(seed)
        n = 300
        # coarse values so plenty of rows end up close together
        df = pd.DataFrame({
            "a": rng.integers(0, 6, n) * 0.25 + rng.normal(0, 0.05, n),
            "b": rng.integers(0, 6, n) * 0.25 + rng.normal(0, 0.05, n),
            "c": rng.normal(0, 1, n),
            "y": rng.integers(0, 2, n),
        })
        perm = rng.permutation(n)
        sr = SplitResult(perm[:180], perm[180:240], perm[240:])
        tol = 0.3
        rep = audit(df, sr, "y", near_duplicate_columns=["a", "b", "c"],
                    near_duplicate_tolerance=tol)

        x = df[["a", "b", "c"]].to_numpy()

        def has_match(i, refs):
            return bool(len(refs)) and np.abs(x[refs] - x[i]).max(axis=1).min() <= tol

        expected = sum(has_match(i, sr.train_idx) for i in sr.val_idx)
        expected += sum(has_match(i, np.concatenate([sr.train_idx, sr.val_idx]))
                        for i in sr.test_idx)
        w = self._warn(rep)
        got = w.evidence["count"] if w else 0
        assert got == expected
        if w:
            for ex in w.evidence["examples"]:
                d = np.abs(x[ex["index"]] - x[ex["match_index"]]).max()
                assert d <= tol and ex["distance"] == pytest.approx(d, abs=1e-6)

    def test_crowded_buckets_finish_quickly(self):
        import time
        rng = np.random.default_rng(0)
        n = 20_000
        # every row sits in a handful of buckets, the worst case for the index
        df = pd.DataFrame({c: rng.integers(0, 3, n) * 0.01 for c in "abcde"})
        df["y"] = rng.integers(0, 2, n)
        perm = rng.permutation(n)
        sr = SplitResult(perm[:14_000], perm[14_000:17_000], perm[17_000:])
        start = time.perf_counter()
        audit(df, sr, "y", near_duplicate_columns=list("abcde"),
              near_duplicate_tolerance=0.05)
        assert time.perf_counter() - start < 30
