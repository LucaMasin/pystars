# Changelog

All notable changes to PyStars are recorded here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow
[Semantic Versioning](https://semver.org/).

## [Unreleased]

### Fixed

- Significance brackets and compact-letter labels now clear all rendered data
  artists across the annotated x interval, including unmapped categories and
  sibling hue cells.
- Significance brackets and compact-letter labels now stay inside the axes
  after y-limit expansion on linear, log, and inverted axes, including with
  `y_offset`, constrained or tight layout, and multi-level stacks. Expansion
  keeps at least 40% of the axes height for data, adds no extra headroom for
  zero `y_offset`, and draws tall stacks with a `UserWarning` when they
  overflow above the axes. Greedy bracket placement keeps intersecting
  brackets and labels separated by a full level step at any data height.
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

[Unreleased]: https://github.com/LucaMasin/pystars/compare/v0.1.0...HEAD
[0.1.0]: https://github.com/LucaMasin/pystars/releases/tag/v0.1.0
