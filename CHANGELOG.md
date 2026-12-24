# Changelog

All notable changes to PyStars are recorded here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow
[Semantic Versioning](https://semver.org/).

## [Unreleased]

## [0.2.0] - 2026-12-24

### Changed

- `adjust_pairwise()` now emits a `UserWarning` when the input p-value column
  is already multiplicity-adjusted, using the `p_adjust` provenance column now
  recorded by Tukey, Games-Howell, and Dunn post-hoc tables. Unadjusted Dunn
  tables (`p_adjust=None`) and arbitrary user tables do not warn.

### Fixed

- Zero-variance samples are treated as not assessable for normality, so the
  dispatcher routes them to non-parametric tests instead of returning invalid
  parametric p-values. Direct calls that cannot produce a valid statistic now
  raise `ValueError`: constant paired differences, both independent groups
  constant, one-way ANOVA when every group is constant, and Welch's ANOVA when
  any group has zero variance.
- Paired data with no complete subject pairs now raise a clear `ValueError` in
  `test()`, `ttest()`, and `wilcoxon()` instead of an internal `AssertionError`.
  `ttest()` now raises `ValueError` when an independent group has fewer than 2
  observations or paired data has fewer than 2 complete pairs, and two-way
  ANOVA raises `ValueError` for all-constant data or too few observations
  instead of `KeyError` or an internal backend error.
- `test(..., paired=True)` with a list of factor columns now always raises a
  helpful `ValueError` instead of running an unpaired two-way ANOVA or
  reporting a repeated-measures error.
- Independent tests, assumption checks, and post-hoc tests on wide data now
  accept a repeated row index instead of rejecting it as duplicate subjects.
  Paired tests on wide data still validate subject uniqueness.
- Significance brackets and compact-letter labels now clear violin bodies,
  including hue-dodged and split violins, without treating axis-spanning
  reference shading as data.
- A `label_map` that maps two different selected groups to the same visual
  target now raises `ValueError` instead of overwriting a comparison in
  compact-letter mode.
- `annotate_significance` now validates `line_kws`, `text_kws`, and `label_map`
  values up front, including in compact-letter mode, raising `ValueError`
  before adding artists or changing limits while still accepting Matplotlib
  `Line2D` and `Text` properties. Unused tuple `label_map` entries no longer
  break identity mappings, repeated shared post-hoc child results are no longer
  treated as cycles, and the multicolored point-collection error suggests
  `dodge=True`.

## [0.1.0] - 2026-12-18

First tagged release. It covers the continuous-data tests.

### Added

- Student, Welch, and paired t-tests, Mann-Whitney U, Wilcoxon signed-rank,
  one-way ANOVA, Welch ANOVA, Kruskal-Wallis, and two-way ANOVA.
- Tukey, Games-Howell, and Dunn post-hoc tests.
- Normality and equal-variance checks with a small-sample guard.
- `pystars.test()`, a dispatcher that checks assumptions and picks the test.
- Long and wide input, `TestResult` with dataframe export and rich printing.
- Batch and pairwise multiple-comparison corrections.
- `annotate_significance()` for brackets, stars, and compact letters on
  Matplotlib axes.
- `pystars.__version__` and `pystars.show_versions()` to record the PyStars
  release, Git commit, and dependency versions of an analysis.

### Fixed

- The README no longer tells users to run `uv add pystars`, which installs an
  unrelated package from PyPI. It now installs from GitHub.

[Unreleased]: https://github.com/LucaMasin/pystars/compare/v0.2.0...HEAD
[0.2.0]: https://github.com/LucaMasin/pystars/compare/v0.1.0...v0.2.0
[0.1.0]: https://github.com/LucaMasin/pystars/releases/tag/v0.1.0
