"""
Facebook network at β=0.05: classical metrics only, deterministic top-k seeds.

statistical_tests.py runs at β=0.1, where almost the whole network is infected
and the methods are hard to separate. This script reruns the same comparison at
β=0.05, the setting used for the README's Key Results, and saves its own files
so neither set of results overwrites the other.

Run: python facebook_beta005_tests.py
"""

import random

import numpy as np
import pandas as pd

from src.data_loader import load_from_csv
from src.significance import run_significance_tests
from src.simulation import collect_spread_scores

SEED_K = 10
BETA = 0.05
GAMMA = 0.05
RUNS = 100
ALPHA = 0.05
RANDOM_SEED = 42
METRICS = ["degree", "betweenness", "closeness", "pagerank"]


def main():
    random.seed(RANDOM_SEED)
    np.random.seed(RANDOM_SEED)

    G = load_from_csv("data/facebook.csv")
    n = G.number_of_nodes()
    metrics_df = pd.read_csv("data/facebook_metrics.csv")

    scores = {}
    for metric in METRICS:
        seeds = metrics_df.nlargest(SEED_K, metric)["node"].tolist()
        scores[metric.capitalize()] = collect_spread_scores(G, seeds, BETA, GAMMA, RUNS)

    _, pairwise, bonferroni = run_significance_tests(scores, ALPHA)
    summary = pd.DataFrame({
        "Method": list(scores),
        "Mean Spread": [round(np.mean(s), 2) for s in scores.values()],
        "Std Dev": [round(np.std(s), 2) for s in scores.values()],
        "% Infected": [round(100 * np.mean(s) / n, 2) for s in scores.values()],
    }).sort_values("Mean Spread", ascending=False)

    summary.to_csv("data/facebook_beta005_summary.csv", index=False)
    pairwise.to_csv("data/facebook_beta005_significance.csv", index=False)
    pd.DataFrame(scores).to_csv("data/facebook_beta005_raw_scores.csv", index=False)

    print(summary.to_string(index=False))
    print(f"\nBonferroni-corrected alpha: {bonferroni:.6f}")
    print(pairwise.to_string(index=False))


if __name__ == "__main__":
    main()
