"""Tests for pystars.dispatcher: auto-selection of tests based on the flowchart."""

import math

import numpy as np
import pandas as pd
import pytest

from pystars.dispatcher import test
from pystars.result import TestResult


@pytest.fixture
def rng():
    return np.random.default_rng(2024)


# --------------------------------------------------------------- 2-group data


@pytest.fixture
def two_normal_equal_var():
    """2 groups, normal, equal variance → Student's t-test.

    Uses a dedicated seed (2021) and n=80 so that both Shapiro-Wilk and
    Levene's tests pass reliably.
    """
    rng = np.random.default_rng(2021)
    return pd.DataFrame(
        {
            "group": ["wt"] * 80 + ["mut"] * 80,
            "value": np.concatenate([rng.normal(10, 2, 80), rng.normal(15, 2, 80)]),
        }
    )


@pytest.fixture
def two_normal_unequal_var(rng):
    """2 groups, normal, unequal variance → Welch's t-test."""
    return pd.DataFrame(
        {
            "group": ["wt"] * 50 + ["mut"] * 50,
            "value": np.concatenate([rng.normal(10, 1, 50), rng.normal(15, 10, 50)]),
        }
    )


@pytest.fixture
def two_nonnormal(rng):
    """2 groups, non-normal → Mann-Whitney U."""
    return pd.DataFrame(
        {
            "group": ["wt"] * 50 + ["mut"] * 50,
            "value": np.concatenate([rng.exponential(5, 50), rng.exponential(10, 50)]),
        }
    )


@pytest.fixture
def paired_normal(rng):
    """Paired, normal differences → Paired t-test."""
    subjects = [f"s{i}" for i in range(30)]
    baseline = rng.normal(10, 2, 30)
    treatment = baseline + rng.normal(3, 1, 30)
    return pd.DataFrame(
        {
            "group": ["pre"] * 30 + ["post"] * 30,
            "subject": subjects * 2,
            "value": np.concatenate([baseline, treatment]),
        }
    )


@pytest.fixture
def paired_small_n(rng):
    """Paired, very small n → differences non-normal → Wilcoxon."""
    subjects = [f"s{i}" for i in range(4)]
    baseline = np.array([10.0, 10.0, 10.0, 10.0])
    treatment = np.array([12.0, 11.0, 10.5, 25.0])  # one outlier → non-normal diffs
    return pd.DataFrame(
        {
            "group": ["pre"] * 4 + ["post"] * 4,
            "subject": subjects * 2,
            "value": np.concatenate([baseline, treatment]),
        }
    )


# --------------------------------------------------------------- >2-group data


@pytest.fixture
def three_normal_equal_var(rng):
    """3 groups, normal, equal variance, different means → One-way ANOVA + Tukey."""
    return pd.DataFrame(
        {
            "group": ["ctrl"] * 30 + ["low"] * 30 + ["high"] * 30,
            "value": np.concatenate(
                [rng.normal(10, 2, 30), rng.normal(14, 2, 30), rng.normal(18, 2, 30)]
            ),
        }
    )


@pytest.fixture
def three_normal_unequal_var(rng):
    """3 groups, normal, unequal variance, different means → Welch ANOVA + Games-Howell."""
    return pd.DataFrame(
        {
            "group": ["ctrl"] * 30 + ["low"] * 30 + ["high"] * 30,
            "value": np.concatenate(
                [rng.normal(10, 1, 30), rng.normal(14, 5, 30), rng.normal(18, 10, 30)]
            ),
        }
    )


@pytest.fixture
def three_nonnormal(rng):
    """3 groups, non-normal, different distributions → Kruskal-Wallis + Dunn."""
    return pd.DataFrame(
        {
            "group": ["ctrl"] * 50 + ["low"] * 50 + ["high"] * 50,
            "value": np.concatenate(
                [rng.exponential(5, 50), rng.exponential(10, 50), rng.exponential(20, 50)]
            ),
        }
    )


@pytest.fixture
def three_same_mean(rng):
    """3 groups, normal, equal variance, same mean → non-significant ANOVA."""
    return pd.DataFrame(
        {
            "group": ["ctrl"] * 30 + ["low"] * 30 + ["high"] * 30,
            "value": np.concatenate(
                [rng.normal(10, 2, 30), rng.normal(10, 2, 30), rng.normal(10, 2, 30)]
            ),
        }
    )


# --------------------------------------------------------------- factorial data


@pytest.fixture
def twoway_data(rng):
    """2×2 factorial design with an interaction."""
    rows = []
    for geno in ["wt", "ko"]:
        for time in ["d0", "d1"]:
            effect = 10
            if geno == "ko" and time == "d1":
                effect = 16
            elif geno == "ko":
                effect = 11
            elif time == "d1":
                effect = 12
            for v in rng.normal(effect, 2, 20):
                rows.append({"genotype": geno, "time": time, "value": v})
    return pd.DataFrame(rows)


@pytest.fixture
def twoway_main_effect_only():
    """Balanced 2x2 design where only factor A has an effect."""
    rng = np.random.default_rng(100)
    rows = []
    for a in ["a1", "a2"]:
        for b in ["b1", "b2"]:
            mean = 10.0 if a == "a1" else 20.0
            for v in rng.normal(mean, 1.5, 25):
                rows.append({"A": a, "B": b, "value": v})
    return pd.DataFrame(rows)


@pytest.fixture
def twoway_no_effect():
    """Balanced 2x2 design with no factor effects."""
    rng = np.random.default_rng(100)
    rows = []
    for a in ["a1", "a2"]:
        for b in ["b1", "b2"]:
            for v in rng.normal(10.0, 1.5, 25):
                rows.append({"A": a, "B": b, "value": v})
    return pd.DataFrame(rows)


@pytest.fixture
def twoway_interaction_only():
    """Balanced 2x2 design where only the interaction has an effect."""
    rng = np.random.default_rng(100)
    means = {
        ("a1", "b1"): 10.0,
        ("a1", "b2"): 20.0,
        ("a2", "b1"): 20.0,
        ("a2", "b2"): 10.0,
    }
    rows = []
    for (a, b), mean in means.items():
        for v in rng.normal(mean, 1.5, 25):
            rows.append({"A": a, "B": b, "value": v})
    return pd.DataFrame(rows)


# ================================================================ tests


class TestTwoGroupDispatch:
    def test_normal_equal_var_student_t(self, two_normal_equal_var):
        result = test(two_normal_equal_var, value="value", group="group")
        assert result.test_name == "Student's t-test"
        assert result.assumptions is not None
        assert "normality" in result.assumptions
        assert "equal_variance" in result.assumptions
        assert result.p_value < 0.05

    def test_normal_unequal_var_welch_t(self, two_normal_unequal_var):
        result = test(two_normal_unequal_var, value="value", group="group")
        assert result.test_name == "Welch's t-test"
        assert result.assumptions is not None
        assert result.p_value < 0.05

    def test_nonnormal_mann_whitney(self, two_nonnormal):
        result = test(two_nonnormal, value="value", group="group")
        assert result.test_name == "Mann-Whitney U test"
        assert result.assumptions is not None
        assert "normality" in result.assumptions

    def test_paired_normal_paired_t(self, paired_normal):
        result = test(paired_normal, value="value", group="group", subject="subject", paired=True)
        assert result.test_name == "Paired t-test"
        assert result.p_value < 0.05

    def test_paired_nonnormal_wilcoxon(self, paired_small_n):
        result = test(paired_small_n, value="value", group="group", subject="subject", paired=True)
        assert result.test_name == "Wilcoxon signed-rank test"

    def test_paired_no_equal_variance_check(self, paired_normal):
        """Paired tests should not check equal_variance (only normality of differences)."""
        result = test(paired_normal, value="value", group="group", subject="subject", paired=True)
        assert result.assumptions is not None
        assert "equal_variance" not in result.assumptions

    def test_small_n_treated_as_nonnormal(self, rng):
        """n < 3 per group should trigger the non-parametric branch."""
        df = pd.DataFrame({"group": ["a", "a", "b", "b"], "value": [1.0, 2.0, 5.0, 6.0]})
        result = test(df, value="value", group="group")
        assert result.test_name == "Mann-Whitney U test"

    def test_constant_group_routes_to_mann_whitney(self):
        rng = np.random.default_rng(11)
        df = pd.DataFrame(
            {
                "group": ["A"] * 8 + ["B"] * 8,
                "value": np.concatenate([np.zeros(8), rng.normal(5, 1, 8)]),
            }
        )
        result = test(df, value="value", group="group")
        assert result.test_name == "Mann-Whitney U test"
        assert result.assumptions is not None
        assert result.assumptions["normality"]["note"] == "skipped: zero variance"
        assert math.isnan(result.assumptions["normality"]["p"])
        assert result.p_value < 0.05

    def test_two_constant_groups_route_to_mann_whitney(self):
        df = pd.DataFrame({"group": ["A"] * 8 + ["B"] * 8, "value": [0.0] * 8 + [1.0] * 8})
        result = test(df, value="value", group="group")
        assert result.test_name == "Mann-Whitney U test"

    def test_paired_constant_differences_route_to_wilcoxon(self):
        df = pd.DataFrame(
            {
                "group": ["pre"] * 5 + ["post"] * 5,
                "subject": [f"s{i}" for i in range(5)] * 2,
                "value": [10.0, 12.0, 14.0, 16.0, 18.0] + [15.0, 17.0, 19.0, 21.0, 23.0],
            }
        )
        result = test(df, value="value", group="group", subject="subject", paired=True)
        assert result.test_name == "Wilcoxon signed-rank test"
        assert result.assumptions is not None
        assert result.assumptions["normality"]["note"] == "skipped: zero variance"

    def test_paired_noisy_constant_differences_route_to_wilcoxon(self):
        df = pd.DataFrame(
            {
                "group": ["pre"] * 5 + ["post"] * 5,
                "subject": [f"s{i}" for i in range(5)] * 2,
                "value": [0.0, 0.1, 0.2, 0.3, 0.4] + [1.0, 1.1, 1.2, 1.3, 1.4],
            }
        )
        result = test(df, value="value", group="group", subject="subject", paired=True)
        assert result.test_name == "Wilcoxon signed-rank test"

    def test_single_group_raises_clear_error(self):
        df = pd.DataFrame({"group": ["wt", "wt"], "value": [1.0, 2.0]})
        with pytest.raises(ValueError, match="at least 2 groups"):
            test(df, value="value", group="group")

    def test_non_numeric_value_raises_clear_error(self):
        df = pd.DataFrame({"group": ["wt", "mut"], "value": ["short", "long"]})
        with pytest.raises(ValueError, match="value.*must be numeric"):
            test(df, value="value", group="group")


class TestManyGroupDispatch:
    def test_normal_equal_var_anova_tukey(self, three_normal_equal_var):
        result = test(three_normal_equal_var, value="value", group="group")
        assert result.test_name == "One-way ANOVA"
        assert result.p_value < 0.05
        assert result.posthoc is not None
        assert isinstance(result.posthoc, TestResult)
        assert result.posthoc.test_name == "Tukey HSD"

    def test_normal_unequal_var_welch_anova_gameshowell(self, three_normal_unequal_var):
        result = test(three_normal_unequal_var, value="value", group="group")
        assert result.test_name == "Welch's ANOVA"
        assert result.p_value < 0.05
        assert result.posthoc is not None
        assert isinstance(result.posthoc, TestResult)
        assert result.posthoc.test_name == "Games-Howell"

    def test_nonnormal_kruskal_dunn(self, three_nonnormal):
        result = test(three_nonnormal, value="value", group="group")
        assert result.test_name == "Kruskal-Wallis test"
        assert result.p_value < 0.05
        assert result.posthoc is not None
        assert isinstance(result.posthoc, TestResult)
        assert result.posthoc.test_name == "Dunn's test"

    def test_zero_variance_group_routes_to_kruskal_and_ignores_shift(self):
        rng = np.random.default_rng(1)
        groups = {"A": np.zeros(8), "B": rng.normal(5, 1, 8), "C": rng.normal(10, 2, 8)}
        p_values = []
        for shift in (0, 1, 100):
            df = pd.DataFrame(
                [
                    {"group": name, "value": value + shift}
                    for name, values in groups.items()
                    for value in values
                ]
            )
            result = test(df, value="value", group="group")
            assert result.test_name == "Kruskal-Wallis test"
            assert result.assumptions is not None
            assert result.assumptions["normality"]["note"] == "skipped: zero variance"
            p_values.append(result.p_value)
        assert p_values[0] < 0.05
        assert p_values[1] == pytest.approx(p_values[0])
        assert p_values[2] == pytest.approx(p_values[0])

    def test_nonsig_anova_no_posthoc(self, three_same_mean):
        result = test(three_same_mean, value="value", group="group")
        assert result.test_name == "One-way ANOVA"
        assert result.p_value > 0.05
        assert result.posthoc is None

    def test_auto_posthoc_false(self, three_normal_equal_var):
        result = test(three_normal_equal_var, value="value", group="group", auto_posthoc=False)
        assert result.test_name == "One-way ANOVA"
        assert result.p_value < 0.05
        assert result.posthoc is None


class TestTwoWayDispatch:
    def test_twoway_anova(self, twoway_data):
        result = test(twoway_data, value="value", group=["genotype", "time"])
        assert "Two-way ANOVA" in result.test_name
        assert result.details is not None
        assert result.p_value < 0.05  # interaction should be significant

    def test_main_effect_only_runs_posthoc_and_reports_all_terms(self, twoway_main_effect_only):
        result = test(twoway_main_effect_only, value="value", group=["A", "B"])
        effects = {effect["source"]: effect for effect in result.extra["effects"]}
        assert set(effects) == {"A", "B", "A * B"}
        assert effects["A"]["p"] < 0.05
        assert effects["B"]["p"] > 0.05
        assert effects["A * B"]["p"] > 0.05
        # The headline fields keep reporting the highest-order interaction.
        assert result.p_value == pytest.approx(effects["A * B"]["p"])
        assert result.statistic == pytest.approx(effects["A * B"]["F"])
        assert result.effect_size["np2"] == pytest.approx(effects["A * B"]["np2"])
        assert result.posthoc is not None
        assert result.posthoc.test_name == "Tukey HSD"
        assert len(result.posthoc.pairwise) == 6

    def test_nothing_significant_skips_posthoc(self, twoway_no_effect):
        result = test(twoway_no_effect, value="value", group=["A", "B"])
        assert all(effect["p"] > 0.05 for effect in result.extra["effects"])
        assert result.posthoc is None

    def test_interaction_only_runs_posthoc(self, twoway_interaction_only):
        result = test(twoway_interaction_only, value="value", group=["A", "B"])
        effects = {effect["source"]: effect for effect in result.extra["effects"]}
        assert effects["A"]["p"] > 0.05
        assert effects["B"]["p"] > 0.05
        assert effects["A * B"]["p"] < 0.05
        assert result.posthoc is not None
        assert result.posthoc.test_name == "Tukey HSD"

    def test_auto_posthoc_false_suppresses_main_effect_posthoc(self, twoway_main_effect_only):
        result = test(
            twoway_main_effect_only,
            value="value",
            group=["A", "B"],
            auto_posthoc=False,
        )
        assert result.posthoc is None

    def test_all_constant_factorial_raises_clear_error(self):
        df = pd.DataFrame(
            {
                "A": ["a1"] * 4 + ["a2"] * 4,
                "B": ["b1", "b2"] * 4,
                "value": [1.0] * 8,
            }
        )
        with pytest.raises(ValueError, match="zero variance"):
            test(df, value="value", group=["A", "B"])

    def test_posthoc_gating_ignores_nan_term_p(self, twoway_main_effect_only, monkeypatch):
        fake = pd.DataFrame(
            [
                {"Source": "A", "F": float("nan"), "p_unc": float("nan"), "np2": float("nan")},
                {"Source": "B", "F": 1.0, "p_unc": 0.5, "np2": 0.02},
                {"Source": "A * B", "F": 2.0, "p_unc": 0.8, "np2": 0.05},
                {
                    "Source": "Residual",
                    "F": float("nan"),
                    "p_unc": float("nan"),
                    "np2": float("nan"),
                },
            ]
        )
        monkeypatch.setattr("pystars.tests_continuous.pg.anova", lambda **kwargs: fake.copy())
        result = test(twoway_main_effect_only, value="value", group=["A", "B"])
        assert math.isnan(result.extra["effects"][0]["p"])
        assert result.posthoc is None

    def test_posthoc_gating_runs_for_other_finite_sig_term_with_nan_present(
        self, twoway_main_effect_only, monkeypatch
    ):
        fake = pd.DataFrame(
            [
                {"Source": "A", "F": float("nan"), "p_unc": float("nan"), "np2": float("nan")},
                {"Source": "B", "F": 4.0, "p_unc": 0.01, "np2": 0.2},
                {"Source": "A * B", "F": 2.0, "p_unc": 0.8, "np2": 0.05},
                {
                    "Source": "Residual",
                    "F": float("nan"),
                    "p_unc": float("nan"),
                    "np2": float("nan"),
                },
            ]
        )
        monkeypatch.setattr("pystars.tests_continuous.pg.anova", lambda **kwargs: fake.copy())
        result = test(twoway_main_effect_only, value="value", group=["A", "B"])
        assert result.posthoc is not None
        assert result.posthoc.test_name == "Tukey HSD"


class TestPairedManyGroups:
    def test_paired_no_complete_pairs_raises_clear_error(self):
        df = pd.DataFrame(
            {
                "group": ["a"] * 3 + ["b"] * 3,
                "subject": range(6),
                "value": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
            }
        )
        with pytest.raises(ValueError, match="complete pair"):
            test(df, value="value", group="group", subject="subject", paired=True)

    def test_paired_more_than_two_groups_raises(self):
        subjects = [f"s{i}" for i in range(5)]
        df = pd.DataFrame(
            {
                "group": ["t0"] * 5 + ["t1"] * 5 + ["t2"] * 5,
                "subject": subjects * 3,
                "value": list(range(15)),
            }
        )
        with pytest.raises(
            ValueError, match="repeated-measures designs with more than 2 conditions"
        ):
            test(df, value="value", group="group", subject="subject", paired=True)

    @pytest.mark.parametrize("second_levels", [["b1"], ["b1", "b2"]])
    def test_paired_with_factor_list_raises(self, second_levels):
        subjects = [f"s{i}" for i in range(5)]
        rows = [
            {"A": a, "B": b, "subject": subject, "value": value}
            for a in ["a1", "a2"]
            for b in second_levels
            for subject in subjects
            for value in [len(a) + len(b) + len(subject)]
        ]
        df = pd.DataFrame(rows)
        with pytest.raises(ValueError, match="factor columns"):
            test(df, value="value", group=["A", "B"], subject="subject", paired=True)


class TestAssumptionsAttached:
    def test_assumptions_dict_present(self, two_normal_equal_var):
        result = test(two_normal_equal_var, value="value", group="group")
        assert result.assumptions is not None
        assert result.assumptions["normality"]["method"] == "shapiro"
        assert result.assumptions["equal_variance"]["method"] == "levene"

    def test_assumptions_p_values_present(self, two_normal_equal_var):
        result = test(two_normal_equal_var, value="value", group="group")
        assert result.assumptions is not None
        assert "p" in result.assumptions["normality"]
        assert "p" in result.assumptions["equal_variance"]

    def test_assumptions_store_alpha_and_passed(self, two_normal_equal_var):
        result = test(two_normal_equal_var, value="value", group="group", alpha=0.01)
        assert result.assumptions is not None
        for name in ["normality", "equal_variance"]:
            sub = result.assumptions[name]
            assert sub["alpha"] == pytest.approx(0.01)
            assert isinstance(sub["passed"], bool)

    def test_assumptions_flatten_to_dataframe_columns(self, two_normal_equal_var):
        result = test(two_normal_equal_var, value="value", group="group", alpha=0.01)
        table = result.to_dataframe()
        assert table.loc[0, "normality_alpha"] == pytest.approx(0.01)
        assert bool(table.loc[0, "normality_passed"]) is result.assumptions["normality"]["passed"]
        assert table.loc[0, "equal_variance_alpha"] == pytest.approx(0.01)
        assert (
            bool(table.loc[0, "equal_variance_passed"])
            is result.assumptions["equal_variance"]["passed"]
        )

    def test_small_n_normality_skipped_display_and_export(self):
        df = pd.DataFrame({"group": ["a", "a", "b", "b"], "value": [1.0, 2.0, 5.0, 6.0]})
        result = test(df, value="value", group="group")
        assert result.test_name == "Mann-Whitney U test"
        assert result.assumptions is not None
        norm = result.assumptions["normality"]
        assert math.isnan(norm["statistic"])
        assert math.isnan(norm["p"])
        assert norm["passed"] is False
        assert norm["note"] == "skipped: n < 3"
        summary = result.summary()
        assert "<0.0001" not in summary
        assert "N/A (n<3)" in summary
        assert "not assessed" in summary
        table = result.to_dataframe()
        assert pd.isna(table.loc[0, "normality_p"])
        assert table.loc[0, "normality_note"] == "skipped: n < 3"

    def test_zero_variance_normality_skipped_display_and_export(self):
        df = pd.DataFrame(
            {
                "group": ["a"] * 8 + ["b"] * 8,
                "value": [0.0] * 8 + list(np.arange(1.0, 9.0)),
            }
        )
        result = test(df, value="value", group="group")
        assert result.assumptions is not None
        norm = result.assumptions["normality"]
        assert math.isnan(norm["statistic"])
        assert math.isnan(norm["p"])
        assert norm["passed"] is False
        assert norm["note"] == "skipped: zero variance"
        summary = result.summary()
        assert "normality (shapiro): p=N/A (not assessed)" in summary
        table = result.to_dataframe()
        assert pd.isna(table.loc[0, "normality_p"])
        assert table.loc[0, "normality_note"] == "skipped: zero variance"


class TestWideFormat:
    def test_wide_two_groups(self):
        df = pd.DataFrame({"wt": [1.0, 2.0, 3.0, 4.0, 5.0], "mut": [6.0, 7.0, 8.0, 9.0, 10.0]})
        result = test(df, format="wide", groups=["wt", "mut"])
        assert isinstance(result, TestResult)
        assert result.p_value < 0.05

    def test_wide_independent_repeated_row_index_works(self):
        df = pd.DataFrame(
            {"wt": [1.0, 2.0, 3.0, 4.0], "mut": [6.0, 7.0, 8.0, 9.0]}, index=[0, 1, 0, 1]
        )
        result = test(df, format="wide", groups=["wt", "mut"])
        assert isinstance(result, TestResult)
        assert result.p_value < 0.05

    def test_wide_paired_repeated_row_index_raises(self):
        df = pd.DataFrame(
            {"wt": [1.0, 2.0, 3.0, 4.0], "mut": [6.0, 7.0, 8.0, 9.0]}, index=[0, 1, 0, 1]
        )
        with pytest.raises(ValueError, match="appears more than once"):
            test(df, format="wide", groups=["wt", "mut"], paired=True)
