# User guide

Detailed usage reference for PyStars. For a quick introduction, see the
[README](../README.md).

- [Auto-selecting dispatcher](#auto-selecting-dispatcher)
- [Direct test functions](#direct-test-functions)
- [Assumption checks](#assumption-checks)
- [Post-hoc tests](#post-hoc-tests)
- [Long and wide data formats](#long-and-wide-data-formats)
- [Result export](#result-export)
- [Multiple-comparison corrections](#multiple-comparison-corrections)
- [Rich printing](#rich-printing)
- [Plot annotation](plotting.md)

## Auto-selecting dispatcher

`pystars.test(...)` walks the decision flowchart described in
[`flowchart.md`](flowchart.md). It selects and runs a test from the number of
groups, pairing, normality, and equal-variance assumptions:

| Data shape | Assumptions | Selected test |
|---|---|---|
| 2 groups, independent | normal and equal variance | Student's t-test |
| 2 groups, independent | normal and unequal variance | Welch's t-test |
| 2 groups, independent | non-normal, small n, or zero variance | Mann-Whitney U |
| 2 groups, paired | normal differences | Paired t-test |
| 2 groups, paired | non-normal or zero-variance differences | Wilcoxon signed-rank |
| More than 2 groups, one factor | normal and equal variance | One-way ANOVA and Tukey HSD |
| More than 2 groups, one factor | normal and unequal variance | Welch's ANOVA and Games-Howell |
| More than 2 groups, one factor | non-normal or any zero-variance group | Kruskal-Wallis and Dunn's test |
| 2 or more factors | Not applicable | Two-way ANOVA (all terms reported, headline is the highest-order interaction) |

Post-hoc tests run automatically when the omnibus test is significant
(`auto_posthoc=True`, the default). Set `auto_posthoc=False` to suppress them.
`paired=True` supports two conditions only. More than two conditions raise a
`ValueError` because PyStars does not support repeated-measures designs with
more than two conditions yet. Passing a list of factor columns with
`paired=True` also raises a `ValueError`; factorial designs are two-way ANOVA
on independent groups, so use `paired=False` for them.

For two or more factors, Tukey HSD runs on the factor combinations when any
ANOVA term, a main effect or the interaction, has `p < alpha`. The result
headline is the highest-order interaction. Every term is listed in the summary,
in `result.extra["effects"]` (keys `source`, `F`, `p`, `np2`), and in
`result.details`. `to_dataframe()` adds columns such as `effect_A_p` and
`effect_A_B_p`.

```python
result = pystars.test(df, value="length", group="group", auto_posthoc=False)
```

## Direct test functions

Each test is also available directly and returns the same `TestResult` type:

```python
pystars.ttest(df, value="length", group="group", welch=True)
pystars.ttest(df, value="length", group="group", subject="animal", paired=True)
pystars.mannwhitney(df, value="length", group="group")
pystars.wilcoxon(df, value="length", group="group", subject="animal")
pystars.anova(df, value="length", group="group")              # one-way
pystars.anova(df, value="length", group="group", welch=True)  # Welch
pystars.kruskal(df, value="length", group="group")
pystars.anova_twoway(df, value="length", group=["genotype", "time"])
```

Direct calls raise `ValueError` when zero variance leaves no valid statistic:
`ttest` when both independent groups are constant or all paired differences
are constant, one-way `anova` when every group is constant, `anova(...,
welch=True)` when any group has zero variance, and `anova_twoway` when all
values are constant. A single constant group in a two-sample t-test or
one-way ANOVA remains valid.

Direct calls also raise `ValueError` when there are too few observations or
pairs for the requested test: paired tests need at least one complete subject
pair, `ttest` needs at least 2 observations per independent group and at least
2 complete pairs when paired, and `anova_twoway` needs enough observations
with residual variation to estimate every term.

## Assumption checks

PyStars exposes normality and equal-variance tests so you can check assumptions
directly. The dispatcher uses the same defaults. Shapiro-Wilk tests normality
for each group or for paired differences, and the median-centered Levene test
checks equal variance. Both use `alpha=0.05`.

Each check returns a `TestResult` whose `extra` dict stores `passed` and
`alpha`. When the dispatcher attaches assumptions to a result, each entry in
`result.assumptions` stores `method`, `statistic`, `p`, `passed`, and `alpha`.

When any group or the paired differences has fewer than 3 observations, PyStars
skips the normality check. A constant group or constant paired differences (zero
range, allowing for floating-point noise) is also skipped because Shapiro-Wilk
cannot assess normality without variation. The result has a NaN statistic and
p-value, `passed` is `False`, and a `note` (in `result.extra` or the assumption
entry) records the reason: `skipped: n < 3` or `skipped: zero variance`.

```python
pystars.check_normality(df, value="length", group="group")
pystars.check_normality(df, value="length", group="group", subject="animal", paired=True)
pystars.check_equal_variance(df, value="length", group="group")
```

## Post-hoc tests

```python
pystars.posthoc_tukey(df, value="length", group="group")
pystars.posthoc_games_howell(df, value="length", group="group")
pystars.posthoc_dunn(df, value="length", group="group", p_adjust="holm")
```

Tukey and Games-Howell p-values are already adjusted for multiple comparisons.
Dunn's test is adjusted by default (`p_adjust="holm"`); pass `p_adjust=None`
for unadjusted p-values. Each post-hoc pairwise table records this provenance
in a `p_adjust` column (`"tukey"`, `"games-howell"`, the Dunn adjustment
method, or `"none"`).

## Long and wide data formats

PyStars accepts both long and wide data formats. You declare the format
explicitly with `format="long"` or `format="wide"`; PyStars never guesses the
schema.

```python
# Long format (default): one row per observation
pystars.test(df, value="length", group="group", subject="animal", format="long")

# Wide format: one column per group
pystars.test(df, format="wide", groups=["wt", "mut"], subject_index="animal")
```

For long format, `value` names the outcome column and `group` names one
grouping column or a list of factor columns. For wide format, `groups` lists
the value columns to melt into groups, and their order sets the group order.
`subject_index` names the subject column. When you omit `subject_index`,
PyStars uses the dataframe's original row index as the subject label, so
paired wide data pairs rows by original row index. Independent tests do not
use subjects, so wide data with a repeated row index (for example after
`pd.concat`) works for them. Paired tests still require unique subject labels
and raise a `ValueError` when the row index or `subject_index` repeats within a
group. Long-format `subject=` input always requires unique subject and group
rows.

Group order is first-seen order for long input and the order given in
`groups=` for wide input. PyStars drops rows with a missing value, group label,
or subject before analysis, and raises a `ValueError` if no rows remain.

## Result export

Every test returns a `TestResult`. Call `result.to_dataframe()` to convert it
to a tidy one-row pandas dataframe for inspection or programmatic pipelines:

```python
result.to_dataframe()
#   test            statistic  p_value  cohen_d  CI95%_0  CI95%_1  normality_p  equal_variance_p  posthoc
# 0 Welch's t-test      2.45     0.025     0.80     0.20     1.40       0.453             0.121      NaN
```

The table flattens each assumption dict, including its `passed` verdict and
`alpha` threshold. A skipped small-sample or zero-variance normality check
stores NaN in the p-value column and records the reason in a note column.

Combine several results into one table:

```python
pystars.to_dataframe([result1, result2, result3])
```

## Multiple-comparison corrections

When you run many primary tests, correct their p-values with Holm, Bonferroni,
Sidak, Benjamini-Hochberg false discovery rate (FDR), or Benjamini-Yekutieli
FDR:

```python
results = [pystars.test(df, value=feature, group="group") for feature in features]

# Attach corrected p-values to TestResult objects.
adjusted = pystars.adjust_results(results, method="fdr_bh")

# Or export directly to a dataframe with correction columns.
table = pystars.to_dataframe(results, p_adjust="fdr_bh")
```

Use `pystars.adjust_pairwise(...)` to apply the same correction helpers to an
arbitrary pairwise comparison table with a p-value column.

`adjust_pairwise(...)` warns with a `UserWarning` when the input table's
`p_adjust` column shows that its p-values are already multiplicity-adjusted
(Tukey, Games-Howell, or Dunn unless `p_adjust="none"`). Passing such a table
adjusts the p-values a second time, so pass unadjusted p-values or use the
post-hoc table as-is. Arbitrary user tables without a `p_adjust` column are
adjusted without a warning. `adjust_results(...)` corrects the primary
`p_value` of each result you pass; it does not change nested post-hoc results
or their pairwise p-values.

## Rich printing

`result.show()` renders a rich panel with the test summary, assumption
verdicts, and the post-hoc pairwise table when present.

```python
result.show()
```
