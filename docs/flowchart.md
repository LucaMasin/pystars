# Biological data test flowchart

Below is a flowchart for choosing a statistical test in biological experiments. It covers typical experiments such as quantitative PCR, imaging quantification, cell counts, fluorescence intensity, RNA sequencing summaries, survival or regeneration assays, and behavior.

```mermaid
flowchart TD
    A[Start: What is your biological question?] --> B{What type of outcome variable?}

    B -->|Continuous measurement\nfluorescence, length, intensity, expression score| C{How many groups?}
    B -->|Counts\ncells, puncta, reads, events| D{Are counts normalized or raw?}
    B -->|Proportions / percentages\nsurvival %, responders, fraction positive| E{Do you have numerator + denominator?}
    B -->|Binary outcome\nyes/no, regenerated/not regenerated| F[Use logistic regression\nor Fisher/Chi-square test]
    B -->|Time-to-event\nsurvival, degeneration time| G[Use Kaplan-Meier + log-rank\nor Cox regression]

    C -->|2 groups| H{Independent or paired?}
    C -->|>2 groups| I{One factor or multiple factors?}

    H -->|Independent| J{Approximately normal?}
    H -->|Paired / matched\nsame animal, same culture, before-after| K{Differences approximately normal?}

    J -->|Yes| L{Equal variance?}
    J -->|No / small n / zero variance / skewed| M[Mann-Whitney U test\nor permutation test]

    L -->|Yes| N[Unpaired Student's t-test]
    L -->|No| O[Welch's t-test]

    K -->|Yes| P[Paired t-test]
    K -->|No / small n / zero variance| Q[Wilcoxon signed-rank test\nor permutation paired test]

    I -->|One factor\n3+ groups| R{Approximately normal?}
    I -->|Two or more factors\ngenotype × time, treatment × injury| S{Independent or repeated measures?}

    R -->|Yes| T{Equal variance?}
    R -->|No / zero variance| U[Kruskal-Wallis test\nthen Dunn's post-hoc]

    T -->|Yes| V[One-way ANOVA\nthen Tukey post-hoc]
    T -->|No| W[Welch ANOVA\nthen Games-Howell post-hoc]

    S -->|Independent samples| X[Two-way / factorial ANOVA\nor linear model]
    S -->|Repeated / matched samples| Y[Repeated-measures ANOVA\nor mixed-effects model]

    D -->|Raw counts| Z{Counts per unit exposure?}
    D -->|Already transformed/normalized\nlog counts, density, rate| AA[Treat as continuous if reasonable\nthen follow continuous branch]

    Z -->|Simple counts, similar exposure| AB[Poisson regression\nor negative binomial if overdispersed]
    Z -->|Different area/time/library size| AC[Poisson/negative binomial regression\nwith offset or normalization factor]

    E -->|Yes| AD{2 groups or more?}
    E -->|No, only percentages| AE[Recover raw numerator/denominator if possible\nAvoid testing percentages alone]

    AD -->|2 groups| AF[Fisher's exact test\nor logistic regression]
    AD -->|>2 groups or covariates| AG[Logistic regression\nor beta-binomial model]

    F --> AH[Adjust for multiple comparisons if testing many genes, regions, timepoints]
    G --> AH
    N --> AH
    O --> AH
    M --> AH
    P --> AH
    Q --> AH
    V --> AH
    W --> AH
    U --> AH
    X --> AH
    Y --> AH
    AB --> AH
    AC --> AH
    AF --> AH
    AG --> AH

    AH --> AI[Report effect size + confidence interval\nnot only p-value]
```

## Practical version for biological experiments

### 1. First decide the experimental unit

Use the independent biological unit as `n`, not the number of images, cells, axons, reads, or regions of interest unless those are truly independent.

Examples:

| Measurement | Usually wrong `n` | Usually correct `n` |
|---|---:|---:|
| 500 cells from 3 animals | 500 cells | 3 animals |
| 20 images from 4 retinas | 20 images | 4 retinas |
| 100 axons from 5 cultures | 100 axons | 5 cultures |
| RNA sequencing reads | read count | biological replicate |

When many cells or axons are nested inside animals or cultures, use either:

```text
average per animal or culture, then test animal-level values
```

Or, preferably, use:

```text
mixed-effects model: cells nested within an animal or culture
```

---

## Common choices

### Two independent groups

Example: wild-type versus mutant axon length.

| Data behavior | Test |
|---|---|
| Roughly normal, similar variance | Student's t-test |
| Roughly normal, unequal variance | Welch's t-test |
| Clearly non-normal, small n, or zero variance | Mann-Whitney U or permutation test |

For biological data, Welch's t-test is often safer than Student's t-test because equal variance is rarely guaranteed.

---

### Two paired groups

Example: before and after treatment in the same culture, or injured versus contralateral eye from the same animal.

| Data behavior | Test |
|---|---|
| Paired differences roughly normal | Paired t-test |
| Paired differences non-normal or zero variance | Wilcoxon signed-rank test |
| Complex repeated design | Mixed-effects model |

---

### More than two groups

Example: control, injury, and injury with drug.

| Data behavior | Test |
|---|---|
| Normal, equal variance | One-way ANOVA with Tukey |
| Normal, unequal variance | Welch ANOVA with Games-Howell |
| Non-normal or zero-variance group | Kruskal-Wallis with Dunn's test |

---

### Two factors

Example:

```text
genotype: WT vs cdKO
time: 0, 1, 3, 7 dpi
```

Use:

```text
two-way ANOVA or linear model
```

Ask whether the factors interact:

```text
Does the effect of genotype depend on time?
```

For repeated measurements or nested data, use:

```text
linear mixed-effects model
```

Example model:

```text
axon_length ~ genotype * time + (1 | animal)
```

---

### Counts

Examples: number of regenerating axons, surviving retinal ganglion cells, or puncta.

| Situation | Test/model |
|---|---|
| Simple count data | Poisson regression |
| Count data with overdispersion | Negative binomial regression |
| Counts over different areas, times, or exposure | Poisson or negative binomial with offset |
| Counts converted to density | Often a linear model or ANOVA, but check the distribution |

Negative binomial models often fit biological count data better than Poisson models because biological counts are frequently overdispersed.

---

### Proportions or percentages

Example:

```text
45 regenerating axons out of 120 total axons
```

Use the raw numbers whenever possible.

| Situation | Test/model |
|---|---|
| Two groups, small n | Fisher's exact test |
| Two or more groups | Logistic regression |
| Overdispersed proportions | Beta-binomial model |
| Repeated or nested proportions | Mixed-effects logistic regression |

Avoid testing percentages alone when the denominators differ a lot.

For example, these are not equally precise:

```text
50% = 1/2
50% = 500/1000
```

---

### Many genes, proteins, regions, or timepoints

If you test many things, correct for multiple comparisons.

| Situation | Correction |
|---|---|
| Few planned comparisons | Holm correction |
| Many exploratory comparisons | Benjamini-Hochberg false discovery rate |
| RNA sequencing or omics | False discovery rate, usually a Benjamini-Hochberg adjusted p-value |

---

## Minimal decision rules for practice

For most biological datasets:

1. Define the biological replicate correctly.
2. Plot the raw data.
3. For two independent groups, default to Welch's t-test unless the data are clearly unsuitable.
4. For three or more groups with unequal variance, use Welch ANOVA and Games-Howell.
5. For genotype by treatment or time designs, use a linear model or two-way ANOVA.
6. For nested cell, axon, or image data, use a mixed-effects model or aggregate per animal.
7. For counts or proportions, use a generalized linear model: logistic, Poisson, or negative binomial.
8. Always report the effect size and confidence interval, not only the p-value.

A compact default flow for your data is:

```text
Is the outcome continuous?
    yes: are samples independent?
        yes: 2 groups use Welch's t-test
             more than 2 groups use Welch ANOVA and Games-Howell
             2 or more factors use a linear model or two-way ANOVA
        no: paired t-test or mixed-effects model

Is the outcome count or proportion?
    count: negative binomial or Poisson model
    proportion: logistic or beta-binomial model

Are cells, images, or axons nested inside animals?
    yes: aggregate per animal or use a mixed-effects model

Are many tests being done?
    yes: correct p-values, usually a false discovery rate or Holm correction
```