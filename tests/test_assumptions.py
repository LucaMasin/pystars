"""Tests for pystars.assumptions: normality and equal-variance checks."""

import math

import numpy as np
import pandas as pd
import pytest

from pystars.assumptions import (
    _check_equal_variance,
    _check_normality,
    check_equal_variance,
    check_normality,
)
from pystars.data import normalize_data
from pystars.result import TestResult


@pytest.fixture
def rng():
    return np.random.default_rng(42)


@pytest.fixture
def normal_long(rng):
    """Long df with 2 normal groups, equal variance."""
    return pd.DataFrame(
        {
            "group": ["wt"] * 50 + ["mut"] * 50,
            "length": np.concatenate([rng.normal(10, 2, 50), rng.normal(12, 2, 50)]),
        }
    )


@pytest.fixture
def nonnormal_long(rng):
    """Long df with 2 groups drawn from exponential (non-normal)."""
    return pd.DataFrame(
        {
            "group": ["wt"] * 50 + ["mut"] * 50,
            "length": np.concatenate([rng.exponential(5, 50), rng.exponential(5, 50)]),
        }
    )


@pytest.fixture
def unequal_var_long(rng):
    """Long df with 2 normal groups, very different variances."""
    return pd.DataFrame(
        {
            "group": ["wt"] * 50 + ["mut"] * 50,
            "length": np.concatenate([rng.normal(10, 1, 50), rng.normal(10, 10, 50)]),
        }
    )


@pytest.fixture
def paired_long(rng):
    """Long df with paired measurements (same subject measured twice)."""
    subjects = [f"s{i}" for i in range(30)]
    baseline = rng.normal(10, 2, 30)
    treatment = baseline + rng.normal(2, 1, 30)
    return pd.DataFrame(
        {
            "group": ["pre"] * 30 + ["post"] * 30,
            "subject": subjects * 2,
            "length": np.concatenate([baseline, treatment]),
        }
    )


class TestNormalityInternal:
    def test_normal_data_not_rejected(self, normal_long):
        data = normalize_data(normal_long, value="length", group="group")
        result = _check_normality(data)
        assert result["method"] == "shapiro"
        assert result["p"] > 0.05
        assert result["passed"] is True
        assert "statistic" in result
        assert result["per_group"] is not None
        assert len(result["per_group"]) == 2

    def test_nonnormal_data_rejected(self, nonnormal_long):
        data = normalize_data(nonnormal_long, value="length", group="group")
        result = _check_normality(data)
        assert result["p"] < 0.05
        assert result["passed"] is False

    def test_paired_checks_differences(self, paired_long):
        data = normalize_data(paired_long, value="length", group="group", subject="subject")
        result = _check_normality(data, paired=True)
        assert result["per_group"] is None
        assert "statistic" in result
        assert "p" in result

    def test_paired_without_subject_raises(self, normal_long):
        data = normalize_data(normal_long, value="length", group="group")
        with pytest.raises(ValueError, match="subject"):
            _check_normality(data, paired=True)

    def test_constant_group_skips_normality_as_zero_variance(self):
        rng = np.random.default_rng(0)
        df = pd.DataFrame(
            {
                "group": ["a"] * 8 + ["b"] * 8,
                "length": np.concatenate([np.zeros(8), rng.normal(5, 1, 8)]),
            }
        )
        data = normalize_data(df, value="length", group="group")
        result = _check_normality(data)
        assert math.isnan(result["statistic"])
        assert math.isnan(result["p"])
        assert result["passed"] is False
        assert result["note"] == "skipped: zero variance"
        assert result["per_group"] is not None
        assert result["per_group"]["p"].isna().all()

    def test_paired_constant_differences_skip_normality_as_zero_variance(self):
        df = pd.DataFrame(
            {
                "group": ["pre"] * 5 + ["post"] * 5,
                "subject": [f"s{i}" for i in range(5)] * 2,
                "length": [10.0, 12.0, 14.0, 16.0, 18.0] + [15.0, 17.0, 19.0, 21.0, 23.0],
            }
        )
        data = normalize_data(df, value="length", group="group", subject="subject")
        result = _check_normality(data, paired=True)
        assert math.isnan(result["statistic"])
        assert math.isnan(result["p"])
        assert result["passed"] is False
        assert result["note"] == "skipped: zero variance"
        assert result["per_group"] is None

    def test_paired_constant_differences_with_float_noise_skip_normality(self):
        df = pd.DataFrame(
            {
                "group": ["pre"] * 5 + ["post"] * 5,
                "subject": [f"s{i}" for i in range(5)] * 2,
                "length": [0.0, 0.1, 0.2, 0.3, 0.4] + [1.0, 1.1, 1.2, 1.3, 1.4],
            }
        )
        data = normalize_data(df, value="length", group="group", subject="subject")
        result = _check_normality(data, paired=True)
        assert math.isnan(result["statistic"])
        assert math.isnan(result["p"])
        assert result["passed"] is False
        assert result["note"] == "skipped: zero variance"

    def test_small_n_treated_as_nonnormal(self, rng):
        """Very small samples (<3) should be treated as non-normal."""
        df = pd.DataFrame({"group": ["wt"] * 2 + ["mut"] * 2, "length": [1.0, 2.0, 3.0, 4.0]})
        data = normalize_data(df, value="length", group="group")
        result = _check_normality(data)
        assert result["passed"] is False

    def test_small_n_returns_nan_statistic_and_p_with_note(self):
        df = pd.DataFrame({"group": ["wt"] * 2 + ["mut"] * 2, "length": [1.0, 2.0, 3.0, 4.0]})
        data = normalize_data(df, value="length", group="group")
        result = _check_normality(data)
        assert math.isnan(result["statistic"])
        assert math.isnan(result["p"])
        assert result["passed"] is False
        assert "skipped" in result["note"]
        assert "n < 3" in result["note"]
        assert result["per_group"] is not None
        assert result["per_group"]["p"].isna().all()

    def test_paired_small_n_returns_nan_statistic_and_p_with_note(self):
        df = pd.DataFrame(
            {
                "group": ["pre", "post", "pre", "post"],
                "subject": ["s1", "s1", "s2", "s2"],
                "length": [1.0, 2.0, 3.0, 4.0],
            }
        )
        data = normalize_data(df, value="length", group="group", subject="subject")
        result = _check_normality(data, paired=True)
        assert math.isnan(result["statistic"])
        assert math.isnan(result["p"])
        assert result["passed"] is False
        assert "skipped" in result["note"]
        assert "n < 3" in result["note"]
        assert result["per_group"] is None

    def test_per_group_table_preserves_first_seen_order(self):
        df = pd.DataFrame(
            {
                "group": ["zeta"] * 5 + ["alpha"] * 5,
                "length": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0],
            }
        )
        data = normalize_data(df, value="length", group="group")
        result = _check_normality(data)
        assert result["per_group"]["group"].tolist() == ["zeta", "alpha"]

    def test_reports_w_and_p_from_same_group(self):
        """Statistic and p-value must come from the group with the smallest p."""
        df = pd.DataFrame(
            {
                "group": ["a"] * 4 + ["b"] * 50,
                "length": [1.0, 2.0, 3.0, 10.0, *np.arange(50.0)],
            }
        )
        data = normalize_data(df, value="length", group="group")
        result = _check_normality(data)
        per_group = result["per_group"]
        assert per_group is not None
        worst = per_group.loc[per_group["p"].idxmin()]
        # Precondition: the worst W and worst p come from different groups.
        assert per_group["W"].idxmin() != per_group["p"].idxmin()
        assert result["p"] == pytest.approx(worst["p"])
        assert result["statistic"] == pytest.approx(worst["W"])


class TestEqualVarianceInternal:
    def test_equal_var_not_rejected(self, normal_long):
        data = normalize_data(normal_long, value="length", group="group")
        result = _check_equal_variance(data)
        assert result["method"] == "levene"
        assert result["p"] > 0.05
        assert result["passed"] is True

    def test_unequal_var_rejected(self, unequal_var_long):
        data = normalize_data(unequal_var_long, value="length", group="group")
        result = _check_equal_variance(data)
        assert result["p"] < 0.05
        assert result["passed"] is False


class TestPublicAPI:
    def test_check_normality_returns_test_result(self, normal_long):
        result = check_normality(normal_long, value="length", group="group")
        assert isinstance(result, TestResult)
        assert result.test_name == "Shapiro-Wilk normality test"
        assert result.p_value > 0.05

    def test_check_normality_nonnormal(self, nonnormal_long):
        result = check_normality(nonnormal_long, value="length", group="group")
        assert result.p_value < 0.05

    def test_check_equal_variance_returns_test_result(self, normal_long):
        result = check_equal_variance(normal_long, value="length", group="group")
        assert isinstance(result, TestResult)
        assert "Levene" in result.test_name or "levene" in result.test_name
        assert result.p_value > 0.05

    def test_check_equal_variance_unequal(self, unequal_var_long):
        result = check_equal_variance(unequal_var_long, value="length", group="group")
        assert result.p_value < 0.05

    def test_check_normality_alpha_parameter(self, normal_long):
        """With very low alpha, even normal data might be 'rejected'."""
        result = check_normality(normal_long, value="length", group="group", alpha=0.999)
        assert result.extra is not None
        # With alpha=0.999 almost everything is rejected
        assert result.extra["alpha"] == 0.999

    def test_check_normality_zero_variance_public_result(self):
        df = pd.DataFrame(
            {
                "group": ["wt"] * 8 + ["mut"] * 8,
                "length": [0.0] * 8 + list(np.arange(1.0, 9.0)),
            }
        )
        result = check_normality(df, value="length", group="group")
        assert math.isnan(result.statistic)
        assert math.isnan(result.p_value)
        assert result.extra is not None
        assert result.extra["passed"] is False
        assert result.extra["note"] == "skipped: zero variance"
        summary = result.summary()
        assert "N/A" in summary
        assert "nan" not in summary.lower()

    def test_check_normality_small_n_public_result(self):
        df = pd.DataFrame({"group": ["wt"] * 2 + ["mut"] * 2, "length": [1.0, 2.0, 3.0, 4.0]})
        result = check_normality(df, value="length", group="group")
        assert math.isnan(result.statistic)
        assert math.isnan(result.p_value)
        assert result.extra is not None
        assert result.extra["passed"] is False
        assert "skipped" in result.extra["note"]
        summary = result.summary()
        assert "nan" not in summary.lower()
        assert "N/A" in summary

    def test_wide_repeated_row_index_independent_assumption_checks_work(self):
        rng = np.random.default_rng(5)
        df = pd.DataFrame(
            {"wt": rng.normal(10, 1, 20), "mut": rng.normal(12, 1, 20)},
            index=[0, 1] * 10,
        )
        assert math.isfinite(check_normality(df, format="wide", groups=["wt", "mut"]).p_value)
        assert math.isfinite(check_equal_variance(df, format="wide", groups=["wt", "mut"]).p_value)

    def test_wide_repeated_row_index_paired_normality_raises(self):
        df = pd.DataFrame(
            {"wt": [1.0, 2.0, 3.0, 4.0], "mut": [6.0, 7.0, 8.0, 9.0]}, index=[0, 1, 0, 1]
        )
        with pytest.raises(ValueError, match="appears more than once"):
            check_normality(df, format="wide", groups=["wt", "mut"], paired=True)
