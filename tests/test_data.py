"""Tests for pystars.data: long/wide normalization and validation."""

import numpy as np
import pandas as pd
import pytest

from pystars.data import LongData, n_per_group, normalize_data, paired_differences


class TestLongFormat:
    def test_long_passthrough_single_factor(self):
        df = pd.DataFrame(
            {
                "group": ["wt", "wt", "mut", "mut"],
                "length": [1.0, 2.0, 3.0, 4.0],
                "animal": ["a1", "a2", "a3", "a4"],
            }
        )
        result = normalize_data(df, value="length", group="group", subject="animal", format="long")
        assert isinstance(result, LongData)
        assert result.group_cols == ["group"]
        assert result.subject_col == "subject"
        assert result.value_col == "value"
        assert len(result.df) == 4
        assert "value" in result.df.columns
        assert "group" in result.df.columns
        assert "subject" in result.df.columns

    def test_long_without_subject(self):
        df = pd.DataFrame({"genotype": ["wt", "wt", "mut", "mut"], "length": [1.0, 2.0, 3.0, 4.0]})
        result = normalize_data(df, value="length", group="genotype", format="long")
        assert result.subject_col is None
        assert "subject" not in result.df.columns

    def test_long_multi_factor_preserves_factor_columns(self):
        df = pd.DataFrame(
            {
                "genotype": ["wt", "wt", "mut", "mut"],
                "time": ["0", "1", "0", "1"],
                "length": [1.0, 2.0, 3.0, 4.0],
            }
        )
        result = normalize_data(df, value="length", group=["genotype", "time"], format="long")
        assert result.group_cols == ["genotype", "time"]
        assert "genotype" in result.df.columns
        assert "time" in result.df.columns
        assert "group" in result.df.columns
        # composite group combines factors
        assert result.df["group"].nunique() == 4

    def test_long_missing_value_column_raises(self):
        df = pd.DataFrame({"group": ["wt", "mut"]})
        with pytest.raises(ValueError, match="value"):
            normalize_data(df, value="length", group="group", format="long")

    def test_long_missing_group_column_raises(self):
        df = pd.DataFrame({"length": [1.0, 2.0]})
        with pytest.raises(ValueError, match="group"):
            normalize_data(df, value="length", group="genotype", format="long")


class TestWideFormat:
    def test_wide_two_groups_converts_to_long(self):
        df = pd.DataFrame({"wt": [1.0, 2.0], "mut": [3.0, 4.0]})
        result = normalize_data(df, format="wide", groups=["wt", "mut"])
        assert result.group_cols == ["group"]
        assert result.subject_col is not None  # generated from index
        assert len(result.df) == 4
        assert set(result.df["group"].unique()) == {"wt", "mut"}
        assert "value" in result.df.columns
        assert "subject" in result.df.columns

    def test_wide_with_subject_index(self):
        df = pd.DataFrame({"animal": ["a1", "a2"], "wt": [1.0, 2.0], "mut": [3.0, 4.0]})
        result = normalize_data(df, format="wide", groups=["wt", "mut"], subject_index="animal")
        assert result.subject_col == "subject"
        assert set(result.df["subject"].unique()) == {"a1", "a2"}

    def test_n_per_group_preserves_first_seen_order(self):
        df = pd.DataFrame(
            {
                "group": ["zeta", "zeta", "alpha", "alpha", "alpha"],
                "length": [1.0, 2.0, 3.0, 4.0, 5.0],
            }
        )
        data = normalize_data(df, value="length", group="group")
        assert list(n_per_group(data)) == ["zeta", "alpha"]
        assert n_per_group(data) == {"zeta": 2, "alpha": 3}

    def test_paired_differences_follow_first_seen_group_order(self):
        df = pd.DataFrame({"zpre": [1.0, 2.0], "apost": [5.0, 7.0]})
        data = normalize_data(df, format="wide", groups=["zpre", "apost"])
        assert data.df["group"].unique().tolist() == ["zpre", "apost"]
        np.testing.assert_allclose(paired_differences(data), [4.0, 5.0])

    def test_wide_paired_differences_pair_rows_by_original_index(self):
        df = pd.DataFrame(
            {"pre": [10.0, 20.0, 30.0], "post": [12.0, 18.0, 31.0]},
            index=["m1", "m2", "m3"],
        )
        result = normalize_data(df, format="wide", groups=["pre", "post"])
        assert result.df["subject"].unique().tolist() == ["m1", "m2", "m3"]
        np.testing.assert_allclose(
            paired_differences(result),
            (df["post"] - df["pre"]).to_numpy(),
        )

    def test_wide_missing_group_column_raises(self):
        df = pd.DataFrame({"wt": [1.0, 2.0]})
        with pytest.raises(ValueError, match="group"):
            normalize_data(df, format="wide", groups=["wt", "mut"])

    def test_wide_requires_groups(self):
        df = pd.DataFrame({"wt": [1.0, 2.0], "mut": [3.0, 4.0]})
        with pytest.raises(ValueError, match="groups"):
            normalize_data(df, format="wide")


class TestMissingValues:
    def test_long_drops_nan_value_rows(self):
        df = pd.DataFrame(
            {
                "group": ["wt", "wt", "mut", "mut", "mut"],
                "length": [1.0, np.nan, 3.0, 4.0, 5.0],
            }
        )
        data = normalize_data(df, value="length", group="group")
        assert len(data.df) == 4
        assert not data.df["value"].isna().any()
        assert n_per_group(data) == {"wt": 1, "mut": 3}

    def test_long_drops_nan_group_labels(self):
        df = pd.DataFrame({"group": ["wt", np.nan, "mut"], "length": [1.0, 2.0, 3.0]})
        data = normalize_data(df, value="length", group="group")
        assert data.df["group"].tolist() == ["wt", "mut"]
        assert "nan" not in data.df["group"].tolist()

    def test_long_drops_nan_subject_rows(self):
        df = pd.DataFrame(
            {
                "group": ["pre", "post", "pre", "post"],
                "subject": ["s1", "s1", None, "s2"],
                "length": [1.0, 2.0, 3.0, 4.0],
            }
        )
        data = normalize_data(df, value="length", group="group", subject="subject")
        assert len(data.df) == 3
        assert data.df["subject"].notna().all()

    def test_multi_factor_drops_rows_with_missing_factor(self):
        df = pd.DataFrame(
            {
                "genotype": ["wt", None, "mut"],
                "time": ["0", "0", "1"],
                "length": [1.0, 2.0, 3.0],
            }
        )
        data = normalize_data(df, value="length", group=["genotype", "time"])
        assert data.df["group"].tolist() == ["wt::0", "mut::1"]

    def test_all_missing_rows_raise(self):
        df = pd.DataFrame({"group": ["wt", "mut"], "length": [np.nan, np.nan]})
        with pytest.raises(ValueError, match="no rows remain"):
            normalize_data(df, value="length", group="group")

    def test_wide_drops_nan_cells_and_pairs_complete_subjects(self):
        df = pd.DataFrame(
            {
                "pre": [1.0, np.nan, 3.0, 4.0],
                "post": [2.0, 5.0, 4.0, np.nan],
            }
        )
        data = normalize_data(df, format="wide", groups=["pre", "post"])
        assert len(data.df) == 6
        assert not data.df["value"].isna().any()
        np.testing.assert_allclose(paired_differences(data), [1.0, 1.0])

    def test_wide_drops_nan_subject_index_rows(self):
        df = pd.DataFrame(
            {
                "animal": ["a1", None, "a2"],
                "pre": [1.0, 2.0, 3.0],
                "post": [2.0, 3.0, 4.0],
            }
        )
        data = normalize_data(df, format="wide", groups=["pre", "post"], subject_index="animal")
        assert len(data.df) == 4
        assert set(data.df["subject"].unique()) == {"a1", "a2"}

    def test_wide_preserves_index_labels_after_dropping_nan(self):
        df = pd.DataFrame(
            {"pre": [1.0, np.nan, 3.0], "post": [2.0, np.nan, 5.0]},
            index=["a", "b", "c"],
        )
        data = normalize_data(df, format="wide", groups=["pre", "post"])
        assert data.df["subject"].unique().tolist() == ["a", "c"]

    def test_wide_all_missing_raises(self):
        df = pd.DataFrame(
            {
                "animal": [None, None],
                "pre": [1.0, 2.0],
                "post": [3.0, 4.0],
            }
        )
        with pytest.raises(ValueError, match="no rows remain"):
            normalize_data(df, format="wide", groups=["pre", "post"], subject_index="animal")


class TestColumnCollisions:
    def test_unused_value_column_is_ignored(self):
        df = pd.DataFrame(
            {
                "group": ["wt", "wt", "mut", "mut"],
                "value": [100.0, 200.0, 300.0, 400.0],
                "y": [1.0, 2.0, 3.0, 4.0],
            }
        )
        data = normalize_data(df, value="y", group="group")
        assert data.df["value"].tolist() == [1.0, 2.0, 3.0, 4.0]
        assert data.df["group"].tolist() == ["wt", "wt", "mut", "mut"]

    def test_unused_subject_column_is_ignored(self):
        df = pd.DataFrame(
            {
                "group": ["pre", "post"],
                "subject": ["unused", "unused"],
                "animal": ["s1", "s1"],
                "length": [1.0, 2.0],
            }
        )
        data = normalize_data(df, value="length", group="group", subject="animal")
        assert data.df["subject"].tolist() == ["s1", "s1"]
        assert data.df["value"].tolist() == [1.0, 2.0]

    def test_group_column_named_value_raises_clear_error(self):
        df = pd.DataFrame(
            {
                "value": ["ctrl", "ctrl", "trt", "trt"],
                "length": [1.0, 2.0, 3.0, 4.0],
            }
        )
        with pytest.raises(ValueError, match="group column 'value' conflicts"):
            normalize_data(df, value="length", group="value")

    def test_group_column_named_subject_without_subject_param_works(self):
        df = pd.DataFrame(
            {
                "subject": ["a", "a", "b", "b"],
                "length": [1.0, 2.0, 3.0, 4.0],
            }
        )
        data = normalize_data(df, value="length", group="subject")
        assert data.subject_col is None
        assert data.df["group"].tolist() == ["a", "a", "b", "b"]

    def test_group_column_named_subject_with_subject_param_raises(self):
        df = pd.DataFrame(
            {
                "subject": ["a", "a", "b", "b"],
                "animal": ["m1", "m2", "m3", "m4"],
                "length": [1.0, 2.0, 3.0, 4.0],
            }
        )
        with pytest.raises(ValueError, match="conflicts"):
            normalize_data(df, value="length", group="subject", subject="animal")

    def test_subject_column_named_value_works(self):
        df = pd.DataFrame(
            {
                "value": ["s1", "s1", "s2", "s2"],
                "group": ["pre", "post", "pre", "post"],
                "length": [1.0, 2.0, 3.0, 4.0],
            }
        )
        data = normalize_data(df, value="length", group="group", subject="value")
        assert data.df["subject"].tolist() == ["s1", "s1", "s2", "s2"]
        assert data.df["value"].tolist() == [1.0, 2.0, 3.0, 4.0]

    def test_outcome_column_named_group_works(self):
        df = pd.DataFrame(
            {
                "group": [1.0, 2.0, 3.0, 4.0],
                "treatment": ["wt", "wt", "mut", "mut"],
            }
        )
        data = normalize_data(df, value="group", group="treatment")
        assert data.df["value"].tolist() == [1.0, 2.0, 3.0, 4.0]
        assert data.df["group"].tolist() == ["wt", "wt", "mut", "mut"]

    def test_multi_factor_keeps_factors_with_extra_value_column(self):
        df = pd.DataFrame(
            {
                "genotype": ["wt", "wt", "mut", "mut"],
                "time": ["0", "1", "0", "1"],
                "value": [99.0, 98.0, 97.0, 96.0],
                "length": [1.0, 2.0, 3.0, 4.0],
            }
        )
        data = normalize_data(df, value="length", group=["genotype", "time"])
        assert data.group_cols == ["genotype", "time"]
        assert data.df["value"].tolist() == [1.0, 2.0, 3.0, 4.0]
        assert data.df["genotype"].tolist() == ["wt", "wt", "mut", "mut"]
        assert data.df["time"].tolist() == ["0", "1", "0", "1"]
        assert data.df["group"].tolist() == ["wt::0", "wt::1", "mut::0", "mut::1"]

    def test_multi_factor_with_group_column_named_group_raises(self):
        df = pd.DataFrame(
            {
                "group": ["wt", "wt", "mut", "mut"],
                "time": ["0", "1", "0", "1"],
                "length": [1.0, 2.0, 3.0, 4.0],
            }
        )
        with pytest.raises(ValueError, match="group column 'group' conflicts"):
            normalize_data(df, value="length", group=["group", "time"])

    def test_wide_ignores_unused_reserved_column_names(self):
        df = pd.DataFrame(
            {
                "value": [100.0, 200.0],
                "group": ["x", "x"],
                "subject": ["q", "q"],
                "wt": [1.0, 2.0],
                "mut": [3.0, 4.0],
            }
        )
        data = normalize_data(df, format="wide", groups=["wt", "mut"])
        assert data.df["value"].tolist() == [1.0, 2.0, 3.0, 4.0]
        assert data.df["group"].unique().tolist() == ["wt", "mut"]

    def test_wide_group_column_named_value_works(self):
        df = pd.DataFrame({"value": [1.0, 2.0], "mut": [3.0, 4.0]})
        data = normalize_data(df, format="wide", groups=["value", "mut"])
        assert data.df["value"].tolist() == [1.0, 2.0, 3.0, 4.0]
        assert data.df["group"].unique().tolist() == ["value", "mut"]


class TestValidation:
    def test_invalid_format_raises(self):
        df = pd.DataFrame({"group": ["wt"], "length": [1.0]})
        with pytest.raises(ValueError, match="format"):
            normalize_data(df, value="length", group="group", format="square")  # type: ignore[reportArgumentType]

    def test_long_missing_subject_column_raises(self):
        df = pd.DataFrame({"group": ["wt", "mut"], "length": [1.0, 2.0]})
        with pytest.raises(ValueError, match="subject"):
            normalize_data(df, value="length", group="group", subject="animal", format="long")

    def test_single_group_raises_clear_error(self):
        df = pd.DataFrame({"group": ["wt", "wt"], "length": [1.0, 2.0]})
        with pytest.raises(ValueError, match="at least 2 groups"):
            normalize_data(df, value="length", group="group")

    def test_non_numeric_long_value_column_raises_clear_error(self):
        df = pd.DataFrame({"group": ["wt", "mut"], "length": ["short", "long"]})
        with pytest.raises(ValueError, match="length.*must be numeric"):
            normalize_data(df, value="length", group="group")

    def test_non_numeric_wide_group_column_raises_clear_error(self):
        df = pd.DataFrame({"wt": ["short", "long"], "mut": [1.0, 2.0]})
        with pytest.raises(ValueError, match="wt.*must be numeric"):
            normalize_data(df, format="wide", groups=["wt", "mut"])

    def test_duplicate_subject_group_rows_raise_clear_error(self):
        df = pd.DataFrame(
            {
                "group": ["pre", "pre", "post"],
                "subject": ["s1", "s1", "s1"],
                "length": [1.0, 2.0, 3.0],
            }
        )
        with pytest.raises(ValueError, match="subject 's1'.*group 'pre'"):
            normalize_data(df, value="length", group="group", subject="subject")

    def test_wide_duplicate_subject_index_rows_raise_clear_error(self):
        df = pd.DataFrame(
            {
                "animal": ["a1", "a1"],
                "pre": [1.0, 2.0],
                "post": [3.0, 4.0],
            }
        )
        with pytest.raises(ValueError, match="subject 'a1'"):
            normalize_data(df, format="wide", groups=["pre", "post"], subject_index="animal")

    def test_wide_repeated_row_index_normalizes(self):
        df = pd.DataFrame(
            {"wt": [1.0, 2.0, 3.0, 4.0], "mut": [6.0, 7.0, 8.0, 9.0]}, index=[0, 1, 0, 1]
        )
        data = normalize_data(df, format="wide", groups=["wt", "mut"])
        assert len(data.df) == 8
        assert data.subject_col == "subject"

    def test_wide_paired_differences_reject_repeated_row_index(self):
        df = pd.DataFrame(
            {"wt": [1.0, 2.0, 3.0, 4.0], "mut": [6.0, 7.0, 8.0, 9.0]}, index=[0, 1, 0, 1]
        )
        data = normalize_data(df, format="wide", groups=["wt", "mut"])
        with pytest.raises(ValueError, match="appears more than once"):
            paired_differences(data)
