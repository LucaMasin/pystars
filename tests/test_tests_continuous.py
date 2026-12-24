"""Tests for pystars.tests_continuous: t-test, Mann-Whitney, Wilcoxon, ANOVA, Kruskal-Wallis."""

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from pystars.result import TestResult
from pystars.tests_continuous import (
    anova,
    anova_twoway,
    kruskal,
    mannwhitney,
    ttest,
    wilcoxon,
)


@pytest.fixture
def rng():
    return np.random.default_rng(123)


@pytest.fixture
def two_groups_different(rng):
    """Two groups with clearly different means (n=30 each)."""
    return pd.DataFrame(
        {
            "group": ["wt"] * 30 + ["mut"] * 30,
            "length": np.concatenate([rng.normal(10, 2, 30), rng.normal(15, 2, 30)]),
        }
    )


@pytest.fixture
def two_groups_same(rng):
    """Two groups with the same mean."""
    return pd.DataFrame(
        {
            "group": ["wt"] * 30 + ["mut"] * 30,
            "length": np.concatenate([rng.normal(10, 2, 30), rng.normal(10, 2, 30)]),
        }
    )


@pytest.fixture
def paired_data(rng):
    """Paired pre/post measurements with a treatment effect."""
    subjects = [f"s{i}" for i in range(25)]
    baseline = rng.normal(10, 2, 25)
    treatment = baseline + rng.normal(3, 1, 25)
    return pd.DataFrame(
        {
            "group": ["pre"] * 25 + ["post"] * 25,
            "subject": subjects * 2,
            "length": np.concatenate([baseline, treatment]),
        }
    )


@pytest.fixture
def three_groups_different(rng):
    """Three groups with different means."""
    return pd.DataFrame(
        {
            "group": ["ctrl"] * 20 + ["drug_low"] * 20 + ["drug_high"] * 20,
            "length": np.concatenate(
                [rng.normal(10, 2, 20), rng.normal(13, 2, 20), rng.normal(16, 2, 20)]
            ),
        }
    )


@pytest.fixture
def three_groups_unequal_var(rng):
    """Three groups with different means and very unequal variances."""
    return pd.DataFrame(
        {
            "group": ["ctrl"] * 30 + ["low"] * 30 + ["high"] * 30,
            "length": np.concatenate(
                [rng.normal(10, 1, 30), rng.normal(13, 5, 30), rng.normal(16, 10, 30)]
            ),
        }
    )


@pytest.fixture
def twoway_data(rng):
    """2x2 factorial design with an interaction effect."""
    rows = []
    for geno in ["wt", "ko"]:
        for time in ["d0", "d1"]:
            effect = 10
            if geno == "ko" and time == "d1":
                effect = 16  # interaction
            elif geno == "ko":
                effect = 11
            elif time == "d1":
                effect = 12
            vals = rng.normal(effect, 2, 20)
            for v in vals:
                rows.append({"genotype": geno, "time": time, "length": v})
    return pd.DataFrame(rows)


class TestTTest:
    def test_welch_different_means_significant(self, two_groups_different):
        result = ttest(two_groups_different, value="length", group="group")
        assert isinstance(result, TestResult)
        assert result.test_name == "Welch's t-test"
        assert result.p_value < 0.05

    def test_student_different_means_significant(self, two_groups_different):
        result = ttest(two_groups_different, value="length", group="group", welch=False)
        assert result.test_name == "Student's t-test"
        assert result.p_value < 0.05

    def test_same_means_not_significant(self, two_groups_same):
        result = ttest(two_groups_same, value="length", group="group")
        assert result.p_value > 0.05

    def test_paired_significant(self, paired_data):
        result = ttest(paired_data, value="length", group="group", subject="subject", paired=True)
        assert result.test_name == "Paired t-test"
        assert result.p_value < 0.05

    def test_paired_without_subject_raises(self, two_groups_different):
        with pytest.raises(ValueError, match="subject"):
            ttest(two_groups_different, value="length", group="group", paired=True)

    def test_independent_one_observation_per_group_raises(self):
        df = pd.DataFrame({"group": ["a", "b"], "length": [1.0, 2.0]})
        with pytest.raises(ValueError, match="at least 2 observations per group"):
            ttest(df, value="length", group="group")

    def test_independent_single_observation_group_raises(self):
        df = pd.DataFrame({"group": ["a", "a", "b"], "length": [1.0, 2.0, 3.0]})
        with pytest.raises(ValueError, match="at least 2 observations per group"):
            ttest(df, value="length", group="group")

    def test_paired_no_complete_pairs_raises(self):
        df = pd.DataFrame(
            {
                "group": ["a"] * 3 + ["b"] * 3,
                "subject": range(6),
                "length": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
            }
        )
        with pytest.raises(ValueError, match="complete pair"):
            ttest(df, value="length", group="group", subject="subject", paired=True)

    def test_paired_single_complete_pair_raises(self):
        df = pd.DataFrame(
            {
                "group": ["a", "b"],
                "subject": ["s1", "s1"],
                "length": [1.0, 2.0],
            }
        )
        with pytest.raises(ValueError, match="at least 2 complete"):
            ttest(df, value="length", group="group", subject="subject", paired=True)

    def test_paired_duplicate_subject_rows_raise_clear_error(self):
        df = pd.DataFrame(
            {
                "group": ["pre", "pre", "post"],
                "subject": ["s1", "s1", "s1"],
                "length": [1.0, 2.0, 3.0],
            }
        )
        with pytest.raises(ValueError, match="subject 's1'.*group 'pre'"):
            ttest(df, value="length", group="group", subject="subject", paired=True)

    def test_more_than_two_groups_raises(self, three_groups_different):
        with pytest.raises(ValueError, match="2 groups"):
            ttest(three_groups_different, value="length", group="group")

    @pytest.mark.parametrize("welch", [True, False])
    def test_all_groups_constant_raises(self, welch):
        df = pd.DataFrame({"group": ["wt"] * 5 + ["mut"] * 5, "length": [1.0] * 5 + [2.0] * 5})
        with pytest.raises(ValueError):
            ttest(df, value="length", group="group", welch=welch)

    @pytest.mark.parametrize("welch", [True, False])
    def test_one_constant_group_works(self, welch):
        rng = np.random.default_rng(5)
        df = pd.DataFrame(
            {
                "group": ["wt"] * 5 + ["mut"] * 5,
                "length": [0.0] * 5 + list(rng.normal(5, 1, 5)),
            }
        )
        result = ttest(df, value="length", group="group", welch=welch)
        assert np.isfinite(result.statistic)
        assert np.isfinite(result.p_value)

    @pytest.mark.parametrize(
        "treatment",
        [
            pytest.param([15.0, 17.0, 19.0, 21.0, 23.0], id="nonzero-diff"),
            pytest.param([10.0, 12.0, 14.0, 16.0, 18.0], id="zero-diff"),
        ],
    )
    def test_paired_constant_differences_raise(self, treatment):
        df = pd.DataFrame(
            {
                "group": ["pre"] * 5 + ["post"] * 5,
                "subject": [f"s{i}" for i in range(5)] * 2,
                "length": [10.0, 12.0, 14.0, 16.0, 18.0] + treatment,
            }
        )
        with pytest.raises(ValueError):
            ttest(df, value="length", group="group", subject="subject", paired=True)

    def test_paired_constant_differences_with_float_noise_raise(self):
        df = pd.DataFrame(
            {
                "group": ["pre"] * 5 + ["post"] * 5,
                "subject": [f"s{i}" for i in range(5)] * 2,
                "length": [0.0, 0.1, 0.2, 0.3, 0.4] + [1.0, 1.1, 1.2, 1.3, 1.4],
            }
        )
        with pytest.raises(ValueError):
            ttest(df, value="length", group="group", subject="subject", paired=True)

    def test_effect_size_included(self, two_groups_different):
        result = ttest(two_groups_different, value="length", group="group")
        assert "cohen_d" in result.effect_size
        assert "CI95%" in result.effect_size

    def test_wide_format(self):
        df = pd.DataFrame({"wt": [1.0, 2.0, 3.0, 4.0], "mut": [5.0, 6.0, 7.0, 8.0]})
        result = ttest(df, format="wide", groups=["wt", "mut"])
        assert result.p_value < 0.05

    def test_wide_repeated_row_index_independent_works(self):
        df = pd.DataFrame(
            {"wt": [1.0, 2.0, 3.0, 4.0], "mut": [6.0, 7.0, 8.0, 9.0]}, index=[0, 1, 0, 1]
        )
        result = ttest(df, format="wide", groups=["wt", "mut"])
        assert result.p_value < 0.05

    def test_wide_repeated_row_index_paired_raises(self):
        df = pd.DataFrame(
            {"wt": [1.0, 2.0, 3.0, 4.0], "mut": [6.0, 7.0, 8.0, 9.0]}, index=[0, 1, 0, 1]
        )
        with pytest.raises(ValueError, match="appears more than once"):
            ttest(df, format="wide", groups=["wt", "mut"], paired=True)

    def test_wide_paired_without_subject_index_matches_scipy(self):
        df = pd.DataFrame(
            {
                "alpha": [10.0, 12.0, 14.0, 16.0, 18.0],
                "beta": [11.0, 15.0, 13.0, 20.0, 21.0],
            }
        )
        result = ttest(df, format="wide", groups=["alpha", "beta"], paired=True)
        expected = stats.ttest_rel(df["alpha"], df["beta"])
        assert result.statistic == pytest.approx(expected.statistic)
        assert result.p_value == pytest.approx(expected.pvalue)

    def test_wide_paired_group_order_matches_scipy(self):
        df = pd.DataFrame(
            {
                "zpre": [10.0, 20.0, 30.0, 40.0],
                "apost": [12.0, 18.0, 31.0, 50.0],
            }
        )
        forward = ttest(df, format="wide", groups=["zpre", "apost"], paired=True)
        reverse = ttest(df, format="wide", groups=["apost", "zpre"], paired=True)
        expected_forward = stats.ttest_rel(df["zpre"], df["apost"])
        expected_reverse = stats.ttest_rel(df["apost"], df["zpre"])
        assert forward.statistic == pytest.approx(expected_forward.statistic)
        assert reverse.statistic == pytest.approx(expected_reverse.statistic)
        assert forward.p_value == pytest.approx(expected_forward.pvalue)
        expected_d = (df["zpre"].mean() - df["apost"].mean()) / np.sqrt(
            (df["zpre"].var(ddof=1) + df["apost"].var(ddof=1)) / 2
        )
        assert forward.effect_size["cohen_d"] == pytest.approx(expected_d)
        assert reverse.effect_size["cohen_d"] == pytest.approx(-expected_d)

    def test_long_paired_group_order_matches_scipy(self):
        zpre = np.array([10.0, 20.0, 30.0, 40.0, 50.0])
        apost = np.array([12.0, 18.0, 31.0, 50.0, 42.0])
        df = pd.DataFrame(
            {
                "group": ["zpre"] * 5 + ["apost"] * 5,
                "subject": [f"s{i}" for i in range(5)] * 2,
                "length": np.concatenate([zpre, apost]),
            }
        )
        result = ttest(df, value="length", group="group", subject="subject", paired=True)
        expected = stats.ttest_rel(zpre, apost)
        assert result.statistic == pytest.approx(expected.statistic)
        assert result.p_value == pytest.approx(expected.pvalue)
        expected_d = (zpre.mean() - apost.mean()) / np.sqrt(
            (zpre.var(ddof=1) + apost.var(ddof=1)) / 2
        )
        assert result.effect_size["cohen_d"] == pytest.approx(expected_d)

    @pytest.mark.parametrize("welch", [True, False])
    def test_group_order_preserves_first_seen_direction(self, welch):
        zeta = np.array([10.0, 12.0, 14.0, 16.0, 18.0])
        alpha = np.array([20.0, 22.0, 24.0, 26.0, 28.0])
        df = pd.DataFrame(
            {
                "group": ["zeta"] * 5 + ["alpha"] * 5,
                "length": np.concatenate([zeta, alpha]),
            }
        )
        result = ttest(df, value="length", group="group", welch=welch)
        expected = stats.ttest_ind(zeta, alpha, equal_var=not welch)
        assert result.statistic == pytest.approx(expected.statistic)
        assert result.p_value == pytest.approx(expected.pvalue)
        expected_d = (zeta.mean() - alpha.mean()) / np.sqrt(
            ((len(zeta) - 1) * zeta.var(ddof=1) + (len(alpha) - 1) * alpha.var(ddof=1))
            / (len(zeta) + len(alpha) - 2)
        )
        assert result.effect_size["cohen_d"] == pytest.approx(expected_d)

        reversed_df = pd.concat([df.iloc[5:], df.iloc[:5]], ignore_index=True)
        reversed_result = ttest(reversed_df, value="length", group="group", welch=welch)
        expected_reversed = stats.ttest_ind(alpha, zeta, equal_var=not welch)
        assert reversed_result.statistic == pytest.approx(expected_reversed.statistic)
        assert reversed_result.p_value == pytest.approx(expected_reversed.pvalue)
        assert reversed_result.effect_size["cohen_d"] == pytest.approx(-expected_d)


class TestMannWhitney:
    def test_different_distributions_significant(self, two_groups_different):
        result = mannwhitney(two_groups_different, value="length", group="group")
        assert isinstance(result, TestResult)
        assert result.test_name == "Mann-Whitney U test"
        assert result.p_value < 0.05

    def test_same_distribution_not_significant(self, two_groups_same):
        result = mannwhitney(two_groups_same, value="length", group="group")
        assert result.p_value > 0.05

    def test_more_than_two_groups_raises(self, three_groups_different):
        with pytest.raises(ValueError, match="2 groups"):
            mannwhitney(three_groups_different, value="length", group="group")


class TestWilcoxon:
    def test_paired_significant(self, paired_data):
        result = wilcoxon(paired_data, value="length", group="group", subject="subject")
        assert isinstance(result, TestResult)
        assert result.test_name == "Wilcoxon signed-rank test"
        assert result.p_value < 0.05

    def test_without_subject_raises(self, two_groups_different):
        with pytest.raises(ValueError, match="subject"):
            wilcoxon(two_groups_different, value="length", group="group")

    def test_no_complete_pairs_raises(self):
        df = pd.DataFrame(
            {
                "group": ["a"] * 3 + ["b"] * 3,
                "subject": range(6),
                "length": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
            }
        )
        with pytest.raises(ValueError, match="complete pair"):
            wilcoxon(df, value="length", group="group", subject="subject")

    def test_wide_repeated_row_index_raises(self):
        df = pd.DataFrame(
            {"wt": [1.0, 2.0, 3.0, 4.0], "mut": [6.0, 7.0, 8.0, 9.0]}, index=[0, 1, 0, 1]
        )
        with pytest.raises(ValueError, match="appears more than once"):
            wilcoxon(df, format="wide", groups=["wt", "mut"])


class TestAnova:
    def test_one_way_significant(self, three_groups_different):
        result = anova(three_groups_different, value="length", group="group")
        assert isinstance(result, TestResult)
        assert result.test_name == "One-way ANOVA"
        assert result.p_value < 0.05
        assert "np2" in result.effect_size

    def test_welch_significant(self, three_groups_unequal_var):
        result = anova(three_groups_unequal_var, value="length", group="group", welch=True)
        assert result.test_name == "Welch's ANOVA"
        assert result.p_value < 0.05

    def test_two_groups_works(self, two_groups_different):
        result = anova(two_groups_different, value="length", group="group")
        assert result.p_value < 0.05

    def test_welch_with_zero_variance_group_raises(self):
        rng = np.random.default_rng(2)
        df = pd.DataFrame(
            {
                "group": ["a"] * 8 + ["b"] * 8 + ["c"] * 8,
                "length": [0.0] * 8 + list(rng.normal(5, 1, 8)) + list(rng.normal(10, 2, 8)),
            }
        )
        with pytest.raises(ValueError):
            anova(df, value="length", group="group", welch=True)

    @pytest.mark.parametrize(
        "constants",
        [
            pytest.param([0.0, 1.0, 2.0], id="different-constants"),
            pytest.param([0.0, 0.0, 0.0], id="same-constant"),
        ],
    )
    def test_one_way_all_groups_constant_raises(self, constants):
        df = pd.DataFrame(
            {
                "group": np.repeat(["a", "b", "c"], 4),
                "length": np.repeat(constants, 4),
            }
        )
        with pytest.raises(ValueError):
            anova(df, value="length", group="group")

    def test_one_way_one_constant_group_works(self):
        rng = np.random.default_rng(3)
        df = pd.DataFrame(
            {
                "group": ["a"] * 8 + ["b"] * 8 + ["c"] * 8,
                "length": [0.0] * 8 + list(rng.normal(5, 1, 8)) + list(rng.normal(10, 2, 8)),
            }
        )
        result = anova(df, value="length", group="group")
        assert np.isfinite(result.statistic)
        assert np.isfinite(result.p_value)


class TestKruskal:
    def test_significant(self, three_groups_different):
        result = kruskal(three_groups_different, value="length", group="group")
        assert isinstance(result, TestResult)
        assert result.test_name == "Kruskal-Wallis test"
        assert result.p_value < 0.05

    def test_two_groups_works(self, two_groups_different):
        result = kruskal(two_groups_different, value="length", group="group")
        assert result.p_value < 0.05


class TestTwoWayAnova:
    def test_interaction_significant(self, twoway_data):
        result = anova_twoway(twoway_data, value="length", group=["genotype", "time"])
        assert isinstance(result, TestResult)
        assert "Two-way ANOVA" in result.test_name
        assert result.test_name == "Two-way ANOVA (genotype * time)"
        assert result.p_value < 0.05
        assert result.details is not None
        # Details table should contain all sources
        sources = result.details["Source"].tolist()
        assert "genotype" in sources
        assert "time" in sources
        assert "genotype * time" in sources

    def test_interaction_matches_manual_balanced_ss(self):
        cells = {
            ("a1", "b1"): [1.0, 2.0, 3.0, 4.0],
            ("a1", "b2"): [2.0, 3.0, 4.0, 5.0],
            ("a2", "b1"): [3.0, 4.0, 5.0, 6.0],
            ("a2", "b2"): [10.0, 11.0, 12.0, 13.0],
        }
        rows = [
            {"A": a, "B": b, "y": value} for (a, b), values in cells.items() for value in values
        ]
        df = pd.DataFrame(rows)
        result = anova_twoway(df, value="y", group=["A", "B"])

        n = 4
        grand = df["y"].mean()
        mean_a = df.groupby("A")["y"].mean()
        mean_b = df.groupby("B")["y"].mean()
        cell_mean = df.groupby(["A", "B"])["y"].mean()
        ss_ab = sum(
            n * (cell_mean[(a, b)] - mean_a[a] - mean_b[b] + grand) ** 2 for a, b in cell_mean.index
        )
        ss_err = sum(((sub["y"] - sub["y"].mean()) ** 2).sum() for _, sub in df.groupby(["A", "B"]))
        df_err = len(df) - 4
        expected_f = ss_ab / (ss_err / df_err)
        expected_p = stats.f.sf(expected_f, 1, df_err)
        expected_np2 = ss_ab / (ss_ab + ss_err)

        assert result.test_name == "Two-way ANOVA (A * B)"
        assert result.statistic == pytest.approx(expected_f)
        assert result.p_value == pytest.approx(expected_p)
        assert result.effect_size["np2"] == pytest.approx(expected_np2)

    def test_all_terms_match_manual_balanced_ss(self):
        cells = {
            ("a1", "b1"): [1.0, 2.0, 3.0, 4.0],
            ("a1", "b2"): [2.0, 3.0, 4.0, 5.0],
            ("a2", "b1"): [3.0, 4.0, 5.0, 6.0],
            ("a2", "b2"): [10.0, 11.0, 12.0, 13.0],
        }
        rows = [
            {"A": a, "B": b, "y": value} for (a, b), values in cells.items() for value in values
        ]
        df = pd.DataFrame(rows)
        result = anova_twoway(df, value="y", group=["A", "B"])

        n_cell = 4
        n_a = 2
        n_b = 2
        n = len(df)
        grand = df["y"].mean()
        mean_a = df.groupby("A")["y"].mean()
        mean_b = df.groupby("B")["y"].mean()
        cell_mean = df.groupby(["A", "B"])["y"].mean()
        ss_a = n_cell * n_b * sum((mean_a[a] - grand) ** 2 for a in mean_a.index)
        ss_b = n_cell * n_a * sum((mean_b[b] - grand) ** 2 for b in mean_b.index)
        ss_ab = sum(
            n_cell * (cell_mean[(a, b)] - mean_a[a] - mean_b[b] + grand) ** 2
            for a, b in cell_mean.index
        )
        ss_err = sum(((sub["y"] - sub["y"].mean()) ** 2).sum() for _, sub in df.groupby(["A", "B"]))
        df_err = n - n_a * n_b
        expected = {"A": ss_a, "B": ss_b, "A * B": ss_ab}

        assert result.extra is not None
        effects = {effect["source"]: effect for effect in result.extra["effects"]}
        assert set(effects) == set(expected)
        details = result.details.set_index("Source")
        for source, ss in expected.items():
            f_value = ss / (ss_err / df_err)
            p_value = stats.f.sf(f_value, 1, df_err)
            np2 = ss / (ss + ss_err)
            assert effects[source]["F"] == pytest.approx(f_value)
            assert effects[source]["p"] == pytest.approx(p_value)
            assert effects[source]["np2"] == pytest.approx(np2)
            assert details.loc[source, "F"] == pytest.approx(f_value)
            assert details.loc[source, "p_unc"] == pytest.approx(p_value)
            assert details.loc[source, "np2"] == pytest.approx(np2)

        interaction = effects["A * B"]
        assert result.statistic == pytest.approx(interaction["F"])
        assert result.p_value == pytest.approx(interaction["p"])
        assert result.effect_size["np2"] == pytest.approx(interaction["np2"])

    def test_all_terms_visible_in_summary_and_dataframe(self, twoway_data):
        result = anova_twoway(twoway_data, value="length", group=["genotype", "time"])
        sources = [effect["source"] for effect in result.extra["effects"]]
        assert sources == ["genotype", "time", "genotype * time"]
        assert "Residual" not in sources

        summary = result.summary()
        for source in sources:
            assert f"{source}: F=" in summary
        assert "Effects:" in summary

        table = result.to_dataframe()
        assert len(table) == 1
        effects = {effect["source"]: effect for effect in result.extra["effects"]}
        assert table.loc[0, "effect_genotype_F"] == pytest.approx(effects["genotype"]["F"])
        assert table.loc[0, "effect_genotype_p"] == pytest.approx(effects["genotype"]["p"])
        assert table.loc[0, "effect_genotype_np2"] == pytest.approx(effects["genotype"]["np2"])
        assert table.loc[0, "effect_time_p"] == pytest.approx(effects["time"]["p"])
        assert table.loc[0, "effect_genotype_time_p"] == pytest.approx(
            effects["genotype * time"]["p"]
        )

    def test_interaction_lookup_ignores_row_order(self, monkeypatch):
        df = pd.DataFrame(
            {"A": ["a1", "a1", "a2", "a2"], "B": ["b1", "b2", "b1", "b2"], "y": [1.0, 2, 3, 4]}
        )
        fake = pd.DataFrame(
            [
                {"Source": "A", "F": 1.0, "p_unc": 0.5, "np2": 0.1},
                {"Source": "A * B", "F": 2.5, "p_unc": 0.01, "np2": 0.2},
                {"Source": "B", "F": 1.5, "p_unc": 0.2, "np2": 0.1},
                {
                    "Source": "Residual",
                    "F": float("nan"),
                    "p_unc": float("nan"),
                    "np2": float("nan"),
                },
            ]
        )
        monkeypatch.setattr("pystars.tests_continuous.pg.anova", lambda **kwargs: fake.copy())
        result = anova_twoway(df, value="y", group=["A", "B"])
        assert result.test_name == "Two-way ANOVA (A * B)"
        assert result.statistic == pytest.approx(2.5)

    def test_three_factor_reports_highest_order_interaction(self):
        rng = np.random.default_rng(7)
        rows = [
            {"F1": a, "F2": b, "F3": c, "y": rng.normal()}
            for a in ["a1", "a2"]
            for b in ["b1", "b2"]
            for c in ["c1", "c2"]
            for _ in range(5)
        ]
        df = pd.DataFrame(rows)
        result = anova_twoway(df, value="y", group=["F1", "F2", "F3"])

        n = 5
        grand = df["y"].mean()
        m1 = df.groupby("F1")["y"].mean()
        m2 = df.groupby("F2")["y"].mean()
        m3 = df.groupby("F3")["y"].mean()
        m12 = df.groupby(["F1", "F2"])["y"].mean()
        m13 = df.groupby(["F1", "F3"])["y"].mean()
        m23 = df.groupby(["F2", "F3"])["y"].mean()
        cell = df.groupby(["F1", "F2", "F3"])["y"].mean()
        ss_123 = sum(
            n
            * (
                cell[(a, b, c)]
                - m12[(a, b)]
                - m13[(a, c)]
                - m23[(b, c)]
                + m1[a]
                + m2[b]
                + m3[c]
                - grand
            )
            ** 2
            for a, b, c in cell.index
        )
        ss_err = sum(
            ((sub["y"] - sub["y"].mean()) ** 2).sum() for _, sub in df.groupby(["F1", "F2", "F3"])
        )
        df_err = len(df) - 8
        expected_f = ss_123 / (ss_err / df_err)
        expected_p = stats.f.sf(expected_f, 1, df_err)
        expected_np2 = ss_123 / (ss_123 + ss_err)

        assert result.test_name == "Two-way ANOVA (F1 * F2 * F3)"
        assert result.statistic == pytest.approx(expected_f)
        assert result.p_value == pytest.approx(expected_p)
        assert result.effect_size["np2"] == pytest.approx(expected_np2)

    def test_three_factor_highest_order_selected_before_last_row(self, monkeypatch):
        rng = np.random.default_rng(0)
        rows = [
            {"F1": a, "F2": b, "F3": c, "y": rng.normal()}
            for a in ["a1", "a2"]
            for b in ["b1", "b2"]
            for c in ["c1", "c2"]
        ]
        df = pd.DataFrame(rows)
        fake = pd.DataFrame(
            [
                {"Source": "F1 * F2", "F": 1.0, "p_unc": 0.4, "np2": 0.1},
                {"Source": "F1 * F2 * F3", "F": 4.4, "p_unc": 0.02, "np2": 0.3},
                {"Source": "F2 * F3", "F": 2.0, "p_unc": 0.1, "np2": 0.2},
                {
                    "Source": "Residual",
                    "F": float("nan"),
                    "p_unc": float("nan"),
                    "np2": float("nan"),
                },
            ]
        )
        monkeypatch.setattr("pystars.tests_continuous.pg.anova", lambda **kwargs: fake.copy())
        result = anova_twoway(df, value="y", group=["F1", "F2", "F3"])
        assert result.test_name == "Two-way ANOVA (F1 * F2 * F3)"
        assert result.statistic == pytest.approx(4.4)

    def test_three_factor_names_c_and_q_work(self):
        rng = np.random.default_rng(3)
        rows = [
            {"C": a, "Q": b, "D": c, "y": rng.normal()}
            for a in ["a1", "a2"]
            for b in ["b1", "b2"]
            for c in ["c1", "c2"]
            for _ in range(4)
        ]
        df = pd.DataFrame(rows)
        result = anova_twoway(df, value="y", group=["C", "Q", "D"])
        assert result.test_name == "Two-way ANOVA (C * Q * D)"
        assert result.details is not None
        assert "C * Q * D" in result.details["Source"].tolist()

    def test_single_factor_raises(self, two_groups_different):
        with pytest.raises(ValueError, match="2 factor"):
            anova_twoway(two_groups_different, value="length", group="group")

    def test_all_constant_data_raises(self):
        df = pd.DataFrame(
            {
                "A": ["a1"] * 4 + ["a2"] * 4,
                "B": (["b1", "b2"] * 4),
                "length": [1.0] * 8,
            }
        )
        with pytest.raises(ValueError, match="zero variance"):
            anova_twoway(df, value="length", group=["A", "B"])

    def test_too_few_observations_raises(self):
        df = pd.DataFrame(
            {
                "A": ["a1", "a1", "a2", "a2"],
                "B": ["b1", "b2", "b1", "b2"],
                "length": [1.0, 2.0, 3.0, 4.0],
            }
        )
        with pytest.raises(ValueError, match="observations"):
            anova_twoway(df, value="length", group=["A", "B"])

    def test_works_with_extra_value_column(self, twoway_data):
        twoway_data = twoway_data.assign(value=[float(i) for i in range(len(twoway_data))])
        result = anova_twoway(twoway_data, value="length", group=["genotype", "time"])
        assert isinstance(result, TestResult)
        assert result.p_value < 0.05
        assert "genotype" in result.details["Source"].tolist()
        assert "time" in result.details["Source"].tolist()
