"""Data normalization: convert long/wide inputs into a canonical long format."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd


@dataclass
class LongData:
    """Canonical long-format representation used by PyStars.

    ``LongData`` is returned by :func:`normalize_data` and is the common input
    representation used by the statistical and assumption-checking functions.
    Users will usually pass their original dataframe to a public test function
    rather than construct this class directly.

    Attributes:
        df: Long-format dataframe with a ``value`` column, a ``group`` column
            (composite string for multi-factor designs), and optional ``subject``
            and individual factor columns.
        group_cols: Names of the factor column(s) in ``df``.
        subject_col: Name of the subject column in ``df`` (``"subject"``) or ``None``.
        value_col: Name of the value column in ``df`` (always ``"value"``).

    Notes:
        For a multi-factor design, ``df["group"]`` contains labels formed by
        joining factor levels with ``"::"``. The original factor columns remain
        available in ``df`` for factorial analyses.
    """

    df: pd.DataFrame
    group_cols: list[str]
    subject_col: str | None
    value_col: str


def normalize_data(
    df: pd.DataFrame,
    *,
    value: str | None = None,
    group: str | list[str] | None = None,
    subject: str | None = None,
    format: Literal["long", "wide"] = "long",
    groups: list[str] | None = None,
    subject_index: str | None = None,
) -> LongData:
    """Normalize an input dataframe into canonical long format.

    Use this function when you need to inspect the representation consumed by
    PyStars, or when writing code around the lower-level API. Most users can
    pass the same arguments directly to :func:`pystars.test` or one of the
    statistical test functions.

    Parameters
    ----------
    df:
        Input observations as a pandas dataframe.
    value:
        For long format, the name of the numeric outcome column. Not used for
        wide format.
    group:
        For long format, the name of the grouping column, or a list of one or
        more factor columns for a factorial design. Not used for wide format.
    subject:
        For long format, the name of the subject or matched-unit column. It is
        required when a paired test is requested. Not used for wide format.
    format:
        Input layout: ``"long"`` (default) expects one observation per row;
        ``"wide"`` expects one group per value column.
    groups:
        For wide format, the value-column names to melt into groups. The order
        supplied here determines the group order used by paired tests.
    subject_index:
        For wide format, an optional subject-id column. If omitted, the input
        row index is converted to subject labels so wide data can support
        paired tests.

    Returns
    -------
    LongData
        Canonical data with columns named ``value`` and ``group``, plus
        ``subject`` and the original factor columns when applicable.

    Notes
    -----
    Rows with a missing value, a missing group label, or a missing subject are
    dropped before the canonical frame is built. If no rows remain, a
    ``ValueError`` is raised.

    Raises
    ------
    ValueError
        If the requested format is invalid, a required column is missing, a
        factor column collides with a canonical column, or no rows remain after
        dropping missing values.

    Examples
    --------
    >>> long_data = normalize_data(df, value="length", group="genotype")
    >>> wide_data = normalize_data(wide_df, format="wide", groups=["control", "treated"])
    """
    if format == "long":
        return _normalize_long(df, value=value, group=group, subject=subject)
    if format == "wide":
        return _normalize_wide(df, groups=groups, subject_index=subject_index)
    raise ValueError(f"format must be 'long' or 'wide', got {format!r}")


def _normalize_long(
    df: pd.DataFrame,
    *,
    value: str | None,
    group: str | list[str] | None,
    subject: str | None,
) -> LongData:
    if value is None:
        raise ValueError("long format requires a `value` column name.")
    if value not in df.columns:
        raise ValueError(f"value column {value!r} not found in dataframe.")
    if group is None:
        raise ValueError("long format requires a `group` column name.")
    group_cols = [group] if isinstance(group, str) else list(group)
    missing = [c for c in group_cols if c not in df.columns]
    if missing:
        raise ValueError(f"group column(s) {missing!r} not found in dataframe.")

    subject_col: str | None = None
    if subject is not None:
        if subject not in df.columns:
            raise ValueError(f"subject column {subject!r} not found in dataframe.")
        subject_col = "subject"

    # Reject factor names that collide with canonical columns we must keep.
    for c in group_cols:
        if c == "value":
            raise ValueError(
                "group column 'value' conflicts with the canonical value column. "
                "Rename the factor column."
            )
        if c == "group" and len(group_cols) > 1:
            raise ValueError(
                "group column 'group' conflicts with the canonical group column. "
                "Rename the factor column in this multi-factor design."
            )
        if c == "subject" and subject is not None:
            raise ValueError(
                "group column 'subject' conflicts with the canonical subject column. "
                "Rename the factor column or pass a different subject column."
            )

    work = df.reset_index(drop=True)
    mask = ~work[value].isna()
    for c in group_cols:
        mask &= ~work[c].isna()
    if subject is not None:
        mask &= ~work[subject].isna()
    kept = work.loc[mask].reset_index(drop=True)
    if kept.empty:
        raise ValueError(
            "no rows remain after dropping missing values. "
            "Check the value, group, and subject columns for missing entries."
        )

    if len(group_cols) > 1:
        group_labels = kept[group_cols].astype(str).agg("::".join, axis=1)
    else:
        group_labels = kept[group_cols[0]].astype(str)

    columns: dict[str, pd.Series] = {"value": kept[value], "group": group_labels}
    for c in group_cols:
        if c == "group" and len(group_cols) == 1:
            continue
        columns[c] = kept[c]
    if subject is not None:
        columns["subject"] = kept[subject]
    out = pd.DataFrame(columns)
    return LongData(df=out, group_cols=group_cols, subject_col=subject_col, value_col="value")


def _normalize_wide(
    df: pd.DataFrame,
    *,
    groups: list[str] | None,
    subject_index: str | None,
) -> LongData:
    if not groups:
        raise ValueError("wide format requires `groups` (list of group column names).")
    missing = [c for c in groups if c not in df.columns]
    if missing:
        raise ValueError(f"group column(s) {missing!r} not found in dataframe.")

    subject_col = "subject"
    work = df.reset_index(drop=True)
    if subject_index is not None:
        if subject_index not in df.columns:
            raise ValueError(f"subject column {subject_index!r} not found in dataframe.")
        subject_source = work[subject_index]
        subjects_from_index = False
    else:
        subject_source = pd.Series(df.index.to_list(), index=work.index)
        subjects_from_index = True

    subject_valid = ~subject_source.isna()
    frames = []
    for g in groups:
        group_mask = subject_valid & ~work[g].isna()
        values = work.loc[group_mask, g].reset_index(drop=True)
        subjects = subject_source.loc[group_mask].reset_index(drop=True)
        if subjects_from_index:
            subjects = subjects.astype(str)
        frames.append(
            pd.DataFrame(
                {
                    "value": values,
                    "group": [str(g)] * len(values),
                    "subject": subjects,
                }
            )
        )
    melted = pd.concat(frames, ignore_index=True)
    if melted.empty:
        raise ValueError(
            "no rows remain after dropping missing values. "
            "Check the group columns and subject column for missing entries."
        )
    melted["group"] = melted["group"].astype(str)
    melted = melted.loc[:, ["value", "group", "subject"]].reset_index(drop=True)
    return LongData(df=melted, group_cols=["group"], subject_col=subject_col, value_col="value")


def paired_differences(data: LongData) -> np.ndarray:
    """Compute per-subject paired differences for a two-group dataset.

    Parameters
    ----------
    data:
        Canonical data from :func:`normalize_data` with a ``subject`` column
        and exactly two groups.

    Returns
    -------
    np.ndarray
        Differences ``group2 - group1`` for each subject present in both groups.
        ``group1`` and ``group2`` are the groups in first-seen order in
        ``data.df``; subjects with a missing measurement are omitted.

    Raises
    ------
    ValueError
        If no subject column is present or the data does not contain exactly
        two groups.
    """
    if data.subject_col is None:
        raise ValueError("paired tests require a subject column.")
    groups = data.df["group"].unique().tolist()
    if len(groups) != 2:
        raise ValueError(f"paired tests require exactly 2 groups, got {len(groups)}.")
    pivot = data.df.pivot(index="subject", columns="group", values="value")
    pivot = pivot.dropna()
    g1, g2 = groups[0], groups[1]
    return (pivot[g2] - pivot[g1]).to_numpy()


def n_per_group(data: LongData) -> dict[str, int]:
    """Return the number of observations in each group.

    Parameters
    ----------
    data:
        Canonical data from :func:`normalize_data`.

    Returns
    -------
    dict[str, int]
        Mapping from each canonical group label to its number of rows.
    """
    return data.df.groupby("group", sort=False)["value"].size().to_dict()
