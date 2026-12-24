# Agent guide

This repository contains a library that automates significance testing for common biological and life sciences data. It provides a simple interface for running statistical tests on pandas dataframes.

## Working rules

- Use `uv` for project commands: `uv run ...`, not bare `python`, `pip`, or global tools. Load the `uv` skill for details.
- Keep user-facing documentation current in proportion to the change. Routine changes usually need no documentation update. Behavior changes update the relevant `docs/` page, and `README.md` changes are rare; see Documentation below.
- Clean up after parallel work. When you merge a worktree branch, remove the worktree (`git worktree remove <path>`) and delete the branch (`git branch -d <name>`) in the same step. Delete scratch files you created. Before you finish, run `git worktree list` and `git branch` and confirm only `main` remains.
- Use test-driven development (TDD) for new features. Add a test in `tests/` before you implement a feature. We do not need to test every function, but each feature and edge case in the core logic needs a test. See the TDD section below.

## Documentation

The documentation layers target different audiences and depths. Keep each
layer doing one job. Most commits do not need to touch documentation.

- `README.md` is a minimal landing page: one-paragraph pitch, installation, a
  runnable quick start, and links. It is not a manual. Never add per-feature
  detail, tables of options, or implementation notes to it.
- `docs/` holds the package documentation pages:
  - `docs/user-guide.md` covers the dispatcher, direct tests, assumption
    checks, post-hoc tests, long and wide input, export, and
    multiple-comparison corrections.
  - `docs/plotting.md` documents `annotate_significance` usage and options.
  - `docs/flowchart.md` contains the test-selection flowchart the dispatcher implements.
  - `docs/analysis-environment.md` describes the shared per-machine environment
    for running analyses and `show_versions()`.
  - `docs/conda-uv-environment.md` describes development environment setup.
- `CHANGELOG.md` records user-visible changes per release.
- `AGENTS.md` is internal guidance for contributors and agents: architecture,
  contracts, rules, roadmap.

Update policy:

- If user-facing behavior changes or a `docs/` page becomes wrong, update that
  page in the same change.
- Internal work such as refactors, tests, and tooling needs no documentation
  change.
- Change `README.md` rarely, only for the pitch, installation, quick start, or
  link list. A new public API that changes how a new user gets started is one
  example. Adding a feature is not, by itself, a reason to touch the README.
- Update `AGENTS.md` when internal guidance or architecture changes, including
  module layout, dispatcher rules, contracts, and rules in this file.

## Architecture

Phase 1 covers continuous-data tests only. The package uses thin modules,
each with a single responsibility:

```
src/pystars/
  data.py              # long/wide normalization -> canonical LongData
  assumptions.py       # _check_normality / _check_equal_variance + public wrappers
  tests_continuous.py  # ttest, mannwhitney, wilcoxon, anova, kruskal, anova_twoway
  posthoc.py           # posthoc_tukey, posthoc_games_howell, posthoc_dunn
  corrections.py       # batch and pairwise multiple-comparison corrections
  result.py            # TestResult dataclass + to_dataframe/summary/__rich__
  dispatcher.py        # test() walks the flowchart
  plotting.py          # annotate_significance(ax, result, ...)
  versions.py          # __version__ and show_versions() (PyStars commit + backend versions)
  __init__.py          # public re-exports
tests/
  test_data.py
  test_assumptions.py
  test_result.py
  test_tests_continuous.py
  test_posthoc.py
  test_dispatcher.py
  test_plotting.py
  test_corrections.py
  test_docstrings.py
  test_versions.py
```

### Data flow

The dispatcher, direct test functions, and assumption checks all call
`normalize_data(...)` to produce a canonical `LongData` with columns `value`,
`group` (a composite `"a::b"` label for multi-factor designs), optional
`subject`, and the original factor columns. Everything downstream operates on
this canonical form, so tests never re-parse user input.

Normalization drops rows whose value, group label, or subject is missing.
Group order is first-seen order for long input and follows `groups=` for wide
input. Wide input without `subject_index` pairs subjects by original row index;
normalization allows repeated row indices there because independent tests
ignore subjects, while paired pivot helpers validate subject uniqueness.
Long-format `subject=` validation stays in normalization.

### Backend

PyStars computes stats with `pingouin` (t-test, ANOVA, Welch ANOVA,
Kruskal-Wallis, Tukey, Games-Howell, effect sizes), `scipy.stats`
(Shapiro-Wilk, Levene), and `scikit-posthocs` (Dunn's test). `TestResult`
wraps their outputs in a uniform shape.

### Dispatcher rules (continuous branch)

```
n_groups = unique(group)
multi-factor (>=2 cols) -> two-way ANOVA (all terms reported; Tukey posthoc if any term sig)
n_groups == 2:
    paired?
        normality of differences -> Paired t-test : Wilcoxon
    independent?
        normal?  equal_var? -> Student t : Welch t
        non-normal / small n (<3) -> Mann-Whitney U
n_groups > 2:
    normal & equal_var -> One-way ANOVA  + (sig? Tukey)
    normal & unequal   -> Welch ANOVA    + (sig? Games-Howell)
    non-normal         -> Kruskal-Wallis + (sig? Dunn, default p_adjust="holm")
```

Post-hoc runs only when `p < alpha` and `auto_posthoc=True`. For factorial
designs, any non-residual term with `p < alpha` triggers post-hoc, and the
dispatcher ignores NaN p-values when deciding.

PyStars does not support repeated-measures designs with more than two
conditions yet, and `paired=True` with more than two groups raises
`ValueError`. `paired=True` with a list of factor columns always raises
`ValueError`; factorial designs are independent-groups only.

### Small-n and zero-variance guard

`assumptions.SMALL_N = 3`. Normality is unreliable below 3 observations, so
`_check_normality` skips Shapiro-Wilk when any group or the paired differences
has fewer than `SMALL_N` observations. It returns NaN for `statistic` and `p`,
sets `passed=False`, and adds a `note` that records the skip. A sample with
zero range, allowing for floating-point noise in paired differences, is also
not assessable for normality and returns the same skipped shape with note
`skipped: zero variance`. The dispatcher then routes to the non-parametric
branch.

Direct `ttest`, `anova`, and `anova_twoway` calls raise `ValueError` when zero
variance leaves no valid statistic: all independent groups constant, constant
paired differences, one-way ANOVA when every group is constant, Welch's ANOVA
when any group has zero variance, and two-way ANOVA when all values are
constant. A single constant group in a two-sample t-test or one-way ANOVA
remains valid.

Paired pivots reject data with no complete subject pairs, and `ttest`
requires at least 2 observations per independent group and at least 2 complete
pairs when paired. Two-way ANOVA turns missing backend statistics or too few
observations into `ValueError` instead of leaking `KeyError` or backend
errors.

### TestResult shape

`TestResult` carries `test_name`, `statistic`, `p_value`, `effect_size` (dict),
`assumptions` (dict or None), `posthoc` (TestResult or list or None),
`pairwise` (DataFrame for post-hoc tables), `details` (DataFrame for ANOVA
tables or per-group normality), `extra` (free-form metadata), and optional
multiple-comparison fields (`p_adjusted`, `p_adjust_method`, `p_adjust_alpha`,
`reject`). Assumption entries carry `passed` and `alpha`, and skipped small-n
or zero-variance checks also carry `note`.

`to_dataframe()` flattens nested dicts (effect sizes, assumptions) into
columns; list values such as `CI95%` expand into `CI95%_0`, `CI95%_1`. The
module-level `to_dataframe()` concatenates several results with a column union.

Post-hoc pairwise tables record p-value adjustment provenance in a `p_adjust`
column (`"tukey"`, `"games-howell"`, Dunn's method, or `"none"`).
`adjust_pairwise` emits a `UserWarning` when that column names a method other
than `"none"`, and stays silent for arbitrary user tables without it.
`adjust_results` adjusts only primary result p-values, never nested post-hoc
tables.

### Pytest collection gotchas

- `TestResult` is a dataclass whose name starts with `Test`. It sets
  `__test__ = False` so pytest skips it.
- The dispatcher function is named `test`. It also sets `__test__ = False`.

### Plot annotation module (`plotting.py`)

`annotate_significance(ax, result, ...)` is an annotation layer for an
*existing* Matplotlib axes. It must not call a plotting function, inspect raw
data, or recompute a test. It only reads rendered artists, draws bracket
`Line2D` and label `Text` artists, and expands y limits to keep them visible.

Key contracts:

- A caller-supplied `comparison_table` overrides everything else. Without
  one, the resolver walks `result.pairwise` and recurses into `result.posthoc`,
  which can be a `TestResult` or a list of `TestResult`s. Cycle detection
  tracks only the active traversal stack, so the same child result listed
  twice is allowed while a real cycle raises.
- For tables, when `p_column="auto"`, use `p_adjusted` if the column is present
  and non-null; otherwise use `p`. Treat `(A, B)` and `(B, A)` as the same
  unordered pair. Duplicates within or across tables raise an error.
- When no pairwise table is present, the caller must pass
  `groups=(left, right)` because `TestResult` intentionally does not retain the
  source group names. The p-value comes from `p_adjusted` if it is finite;
  otherwise it comes from `p_value`.
- `y_offset` adds a signed display-point value uniformly to the entire bracket
  stack and to compact-letter labels. Positive values pad the annotation upward
  in display space; negative values pad it downward. Because the offset is in
  display space, the visual direction matches the user's intent on linear, log,
  and inverted axes. The offset preserves bracket-to-bracket spacing across
  levels.
- Tuple entries in `label_map` such as `(x_category, hue_category)` target a
  specific dodged cell on a Seaborn hue plot. Scalar entries target one x tick.
  Values must be hashable scalars or two-item tuples. A `label_map` must map
  distinct selected groups to distinct visual targets; merging two selected
  groups raises `ValueError` in bracket and letter modes. Unused entries,
  including tuple entries, do not change resolution for selected groups.
- Scalar targets always use the exact x-tick center. For tuple targets, the
  resolver checks in order: a matching vertical bar, a summary marker, a
  filled polygon such as a violin body, a vertical error-bar stem, then the
  inferred center of a point collection. Conflicting candidates at the same
  priority raise an ambiguity error.
- For vertical clearance, bars, raw point collections, summary markers,
  error-bar stems and caps, and filled polygon bodies such as violins all
  contribute, including hue-dodged and split violins. Polygon collections that
  span essentially the axes, and constant-band reference shading from
  `fill_between`, are ignored so `axvspan`, `axhspan`, and `fill_between`
  shading does not become a clearance target. In layered raw-plus-summary
  plots, summary geometry controls x placement without excluding raw-point
  geometry from clearance. Brackets and compact-letter labels clear all
  rendered data artists in the annotated x interval, not only the comparison
  endpoints.
- Capped Seaborn `Line2D` error bars can store caps and stems as finite runs
  separated by `NaN`; parse the vertical stem runs independently. Do not treat
  standalone horizontal lines as caps because they can be reference lines.
- The resolver calls `ax.figure.canvas.draw()` before reading artist geometry,
  so the draw finalizes swarm placement. PyStars tags the artists it creates
  with `gid="pystars_annotation"` so a later call never treats them as data
  geometry.
- The layout places brackets greedily in sorted x-interval order. Each bracket
  sits above the rendered data in its closed x interval and above every
  previously placed bracket whose closed x interval intersects it, clearing
  that bracket and label by at least a full level step. Disjoint brackets may
  use different heights based on their local data. The layout then expands the
  visual top y limit so the complete annotation stack fits inside the axes
  while keeping at least 40% of the axes height for plotted data, and finally
  measures the data and places brackets and labels in the final display-space
  mapping. `y_offset` adds headroom only when it is positive; zero adds no
  extra headroom. This preserves the axis direction on inverted linear and log
  scales. If the stack does not fit in the remaining 60% of axes height,
  expansion is capped at the 40% data visibility floor, annotations are drawn
  overflowing above the axes, and a `UserWarning` suggests a taller figure or
  fewer comparisons.
- Letter mode requires `comparisons="all"` and a complete undirected pairwise
  graph. Missing pairs raise an error naming them.
- By default, labels use four significant figures or scientific notation.
  `p_decimals=N` switches to fixed decimals with a `<` threshold when the value
  rounds to zero. PyStars ignores this option in stars and letters modes.
- Validation uses `matplotlib.rc_context(rc=rc)`, which scopes `rc` to the call
  and never mutates global `rcParams`.
- Reject horizontal `BarContainer`, polar or 3-D axes, non-`Axes` objects, bad
  `mode`, `bracket`, or `alpha`, bad table schemas, non-finite p-values,
  out-of-range p-values, self-pairs, and duplicate unordered pairs. Validate
  `line_kws` and `text_kws` by applying them to throwaway `Line2D` and `Text`
  objects and convert Matplotlib errors to `ValueError`, including reserved
  keys in letter mode, and reject unhashable `label_map` values before drawing
  anything or changing limits. When in doubt, raise a `ValueError` with a
  message that tells the caller what to do.

### Adding a new test

1. Add a function in the appropriate module, such as `tests_continuous.py` for
   a continuous test or a new `tests_counts.py` for Phase 2. The function takes
   a dataframe and column arguments, calls `normalize_data`, runs the test, and
   returns a `TestResult`.
2. Add a test in `tests/` first. Cover the typical case, an edge case such as
   the wrong number of groups or a missing subject for a paired test, and the
   p-value direction.
3. If the test should appear in the flowchart, extend `dispatcher.py` with a
   branch and add a dispatcher test that asserts the dispatcher selects the
   correct test for matching data.
4. Re-export the new function from `src/pystars/__init__.py` and add it to
   `__all__`.
5. If the new function changes what a `docs/` page describes, update that page;
   for example, update `user-guide.md`. Update the dispatcher rules in this
   file if the flowchart changed. Do not add the feature to `README.md`; see
   the Documentation section above.
6. Run `uv run pytest`, `uv run ruff check .`, and `uv run ruff format .`.

## Releases

PyStars is installed from GitHub, not PyPI. The `pystars` name on PyPI belongs
to an unrelated project, so never write `uv add pystars` in docs.

- Add a line under `## [Unreleased]` in `CHANGELOG.md` for each user-visible
  change (added, changed, fixed, removed). Refactors, tests, and tooling need no entry.
- To release: set `version` in `pyproject.toml`, rename `[Unreleased]` to the new
  version with the date, add a fresh empty `[Unreleased]`, update the compare
  links at the bottom, and update the `--tag` in the README and
  `docs/analysis-environment.md`. Commit, then tag and publish:
  `git tag vX.Y.Z && git push origin main vX.Y.Z`, then `gh release create vX.Y.Z --notes-from-tag`
  or paste the changelog section as the notes.
- Use semantic versioning. While the version is below 1.0, a minor bump may
  change behavior.
- `__version__` reads the installed package metadata, so run `uv sync` after
  bumping the version to refresh it in a development checkout.

## Roadmap

- Phase 1 (done) covers continuous tests, including Student, Welch, and paired
  t-tests, Mann-Whitney, Wilcoxon, one-way ANOVA, Welch ANOVA, Kruskal-Wallis,
  two-way ANOVA, post-hoc tests (Tukey, Games-Howell, Dunn), assumption checks,
  long and wide input, dataframe export, rich printing, the auto-dispatcher,
  and batch and pairwise multiple-comparison correction.
- Phase 2 covers counts, such as Poisson and negative binomial regression with
  an offset, and proportions, such as Fisher's exact test, logistic regression,
  and beta-binomial models.
- Phase 3 covers survival analysis with lifelines, including Kaplan-Meier,
  log-rank, and Cox regression, and mixed-effects models for nested cell, axon,
  and image data.

## Test-driven development (TDD)

When adding a new feature, first add a test in the `tests/` directory that defines the expected behavior. Then implement the feature to make the test pass. This keeps features well tested and makes edge cases visible.

### Basic rules

- Add a test for each new feature before you implement it.
- Cover typical use cases and edge cases.
- Keep tests focused on core logic. Do not add pytest coverage for simple wiring or other thin integration glue.
- Use descriptive test names and comments to clarify the purpose of each test.
- Run tests frequently during development to catch issues early.
- Aim for a good balance of test coverage without over-testing trivial code. Focus on testing the behavior and outcomes of features rather than every function.
- Run the full suite with `uv run pytest`.
- Use `uv run pytest -k <test_name>` to run specific tests during development.
