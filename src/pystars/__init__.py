"""PyStars: automated significance testing for biological and life sciences data."""

from pystars.assumptions import check_equal_variance, check_normality
from pystars.corrections import adjust_pairwise, adjust_pvalues, adjust_results
from pystars.dispatcher import test
from pystars.plotting import annotate_significance
from pystars.posthoc import posthoc_dunn, posthoc_games_howell, posthoc_tukey
from pystars.result import TestResult, to_dataframe
from pystars.tests_continuous import (
    anova,
    anova_twoway,
    kruskal,
    mannwhitney,
    ttest,
    wilcoxon,
)
from pystars.versions import __version__, show_versions

__all__ = [
    "__version__",
    "show_versions",
    "TestResult",
    "to_dataframe",
    "adjust_pvalues",
    "adjust_results",
    "adjust_pairwise",
    "test",
    "ttest",
    "mannwhitney",
    "wilcoxon",
    "anova",
    "kruskal",
    "anova_twoway",
    "check_normality",
    "check_equal_variance",
    "posthoc_tukey",
    "posthoc_games_howell",
    "posthoc_dunn",
    "annotate_significance",
]
