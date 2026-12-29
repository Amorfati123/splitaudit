"""Tests for the diagnostic report card."""

import numpy as np
import pandas as pd
import pytest

from splitaudit import diagnose, DiagnosticReport, SplitResult
from splitaudit.score import LeakageScore
from splitaudit.feasibility import FeasibilityReport


def _simple_df(n=100):
    rng = np.random.default_rng(0)
    return pd.DataFrame({
        "f1": rng.normal(size=n),
        "target": rng.choice([0, 1], size=n),
    })


def _grouped_df(n_groups=10, rows_per=10):
    rows = []
    for i in range(n_groups):
        for j in range(rows_per):
            rows.append({"group_id": f"g{i}", "f1": i * rows_per + j, "target": j % 2})
    return pd.DataFrame(rows)


def _time_df(n=100):
    rng = np.random.default_rng(0)
    return pd.DataFrame({
        "timestamp": pd.date_range("2024-01-01", periods=n, freq="D"),
        "f1": rng.normal(size=n),
        "target": rng.choice([0, 1], size=n),
    })


class TestDiagnoseBasic:
    def test_returns_diagnostic_report(self):
        df = _simple_df()
        report = diagnose(df, "target")
        assert isinstance(report, DiagnosticReport)

    def test_has_all_components(self):
        df = _simple_df()
        report = diagnose(df, "target")
        assert isinstance(report.feasibility, FeasibilityReport)
        assert isinstance(report.split_result, SplitResult)
        assert report.audit_report is not None
        assert isinstance(report.leakage_score, LeakageScore)

    def test_feasible_data_gets_score(self):
        df = _simple_df()
        report = diagnose(df, "target")
        assert report.leakage_score.score > 0
        assert report.summary["status"] == "complete"

    def test_infeasible_data_stops_early(self):
        df = pd.DataFrame({"target": [0, 1]})
        report = diagnose(df, "target")
        assert report.feasibility.feasible is False
        assert report.split_result is None
        assert report.leakage_score is None
        assert report.summary["status"] == "infeasible"

    def test_summary_has_grade(self):
        df = _simple_df()
        report = diagnose(df, "target")
        assert "grade" in report.summary
        assert report.summary["grade"] in ("A", "B", "C", "D", "F")

    def test_repr(self):
        df = _simple_df()
        report = diagnose(df, "target")
        r = repr(report)
        assert "score=" in r
        assert "grade=" in r


class TestDiagnoseStrategies:
    def test_group_strategy(self):
        df = _grouped_df()
        report = diagnose(df, "target", strategy="group", groups="group_id")
        assert report.feasibility.feasible is True
        assert report.split_result is not None
        assert report.summary["strategy"] == "group"

    def test_time_strategy(self):
        df = _time_df()
        report = diagnose(df, "target", strategy="time", time_col="timestamp")
        assert report.feasibility.feasible is True
        assert report.split_result is not None

    def test_group_strategy_infeasible(self):
        df = pd.DataFrame({"group": ["A", "A", "B", "B"], "target": [0, 1, 0, 1]})
        report = diagnose(df, "target", strategy="group", groups="group")
        assert report.feasibility.feasible is False


class TestDiagnoseWithEmbeddings:
    def test_similarity_check_integrated(self):
        rng = np.random.default_rng(0)
        n = 50
        df = pd.DataFrame({"f1": range(n), "target": rng.choice([0, 1], size=n)})
        emb = rng.normal(size=(n, 8))
        # make row 0 and 35 near-identical
        emb[35] = emb[0] + rng.normal(scale=0.001, size=8)

        report = diagnose(df, "target", embeddings=emb, similarity_threshold=0.99)
        assert report.split_result is not None
        # should have similarity findings in the audit
        sim_findings = [f for f in report.audit_report.findings
                        if f.id == "similarity_leakage"]
        assert len(sim_findings) >= 1

    def test_no_embeddings_no_sim_check(self):
        df = _simple_df()
        report = diagnose(df, "target")
        sim_findings = [f for f in report.audit_report.findings
                        if f.id == "similarity_leakage"]
        assert len(sim_findings) == 0


class TestDiagnoseRecommendations:
    def test_recommendations_are_strings(self):
        df = _simple_df()
        report = diagnose(df, "target")
        for r in report.recommendations:
            assert isinstance(r, str)

    def test_infeasible_gives_suggestions(self):
        df = pd.DataFrame({"target": [0, 1]})
        report = diagnose(df, "target")
        assert len(report.recommendations) >= 1

    def test_no_duplicate_recommendations(self):
        df = _simple_df()
        report = diagnose(df, "target")
        assert len(report.recommendations) == len(set(report.recommendations))


class TestDiagnoseAuditsGivenColumns:
    """Columns passed to diagnose() are audited whatever the strategy (#23)."""

    def _df(self, n=200):
        rng = np.random.default_rng(0)
        return pd.DataFrame({
            "t": pd.date_range("2024-01-01", periods=n, freq="D"),
            "pid": np.arange(n) % 20,
            "x": rng.normal(size=n),
            "y": rng.integers(0, 2, n),
        })

    @pytest.mark.parametrize("strategy, groups", [("random", None), ("group", "pid")])
    def test_time_checked_for_non_time_strategies(self, strategy, groups):
        d = diagnose(self._df(), "y", strategy=strategy, groups=groups,
                     time_col="t", check_feature_leakage=False)
        errors = [f for f in d.audit_report.findings
                  if f.id == "time_leakage" and f.severity == "error"]
        assert errors
        assert d.leakage_score.components["time_leakage"] < 1.0
        assert d.leakage_score.grade != "A"

    def test_time_split_still_clean(self):
        d = diagnose(self._df(), "y", strategy="time", time_col="t",
                     check_feature_leakage=False)
        assert not [f for f in d.audit_report.findings
                    if f.id == "time_leakage" and f.severity == "error"]

    def test_groups_checked_for_random_strategy(self):
        d = diagnose(self._df(), "y", strategy="random", groups="pid",
                     check_feature_leakage=False)
        assert any(f.id == "group_leakage" and f.severity == "error"
                   for f in d.audit_report.findings)

    def test_no_time_check_without_time_col(self):
        d = diagnose(self._df(), "y", strategy="random", check_feature_leakage=False)
        assert not [f for f in d.audit_report.findings if f.id == "time_leakage"]
