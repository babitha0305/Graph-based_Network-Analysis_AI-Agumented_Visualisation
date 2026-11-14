"""
Reusable Shapiro-Wilk + Bonferroni-corrected significance testing for SIR spread
distributions. Shared by statistical_tests.py (Facebook-only) and
multi_graph_analysis.py (all 10 categories), so both use one tested implementation.
"""

from itertools import combinations
import pandas as pd
from scipy.stats import shapiro, ttest_ind, mannwhitneyu


def run_significance_tests(method_scores: dict, alpha: float = 0.05):
    """
    method_scores: {method_name: [raw SIR spread scores, one per Monte Carlo run]}
    Returns (normality_df, pairwise_df, bonferroni_alpha).
    """
    normality = {}
    normality_rows = []
    for method, scores in method_scores.items():
        w, p = shapiro(scores)
        is_normal = p > alpha
        normality[method] = is_normal
        normality_rows.append({
            "method": method, "w_stat": round(w, 4), "p_value": round(p, 6),
            "normal": is_normal,
        })
    normality_df = pd.DataFrame(normality_rows)

    methods = list(method_scores.keys())
    pairs = list(combinations(methods, 2))
    bonferroni_alpha = alpha / len(pairs)

    rows = []
    for m1, m2 in pairs:
        s1, s2 = method_scores[m1], method_scores[m2]
        both_normal = normality[m1] and normality[m2]
        if both_normal:
            stat, p = ttest_ind(s1, s2)
            test_name = "t-test"
        else:
            stat, p = mannwhitneyu(s1, s2, alternative="two-sided")
            test_name = "Mann-Whitney"
        rows.append({
            "method_1": m1, "method_2": m2, "test": test_name,
            "statistic": round(stat, 4), "p_value": round(p, 6),
            "bonferroni_alpha": round(bonferroni_alpha, 6),
            "significant": p < bonferroni_alpha,
        })
    pairwise_df = pd.DataFrame(rows)
    return normality_df, pairwise_df, bonferroni_alpha
