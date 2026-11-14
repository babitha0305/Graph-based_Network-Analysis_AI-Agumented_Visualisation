"""
Statistical significance testing for SIR spread results.
Runs pairwise t-tests with Bonferroni correction on all method pairs.
Run after analyse.py: python statistical_tests.py
"""

import numpy as np
import pandas as pd

from src.data_loader import load_from_csv, graph_stats
from src.simulation import collect_spread_scores
from src.embeddings import train_node2vec, top_nodes_by_embedding
from src.significance import run_significance_tests

FACEBOOK_CSV  = "data/facebook.csv"
METRICS_CSV   = "data/facebook_metrics.csv"
SEED_K        = 10
BETA          = 0.1
GAMMA         = 0.05
RUNS          = 100
ALPHA         = 0.05

print("=" * 65)
print("Statistical Significance Testing — Facebook Network")
print("=" * 65)

# ── Load data ─────────────────────────────────────────────────────────────────
print("\nLoading graph and pre-computed metrics...")
G = load_from_csv(FACEBOOK_CSV)
metrics_df = pd.read_csv(METRICS_CSV)
stats = graph_stats(G)
print(f"Nodes: {stats['nodes']}  |  Edges: {stats['edges']}")

# ── Collect raw scores per method ─────────────────────────────────────────────
print(f"\nCollecting {RUNS} SIR runs per method (β={BETA}, γ={GAMMA}, k={SEED_K})...")
print("This will take several minutes...\n")

method_scores = {}
classical = ["degree", "betweenness", "closeness", "pagerank"]

for metric in classical:
    seeds = metrics_df.nlargest(SEED_K, metric)["node"].tolist()
    print(f"  Running {metric}...")
    scores = collect_spread_scores(G, seeds, BETA, GAMMA, RUNS)
    method_scores[metric.capitalize()] = scores
    print(f"  {metric}: mean={np.mean(scores):.2f}, std={np.std(scores):.2f}")

# Node2Vec seeds (re-train for reproducibility)
print("\n  Training Node2Vec for seed selection...")
embeddings = train_node2vec(G, num_walks=200, walk_length=30)
n2v_seeds = top_nodes_by_embedding(embeddings, k=SEED_K)
print(f"  Node2Vec seeds: {n2v_seeds}")
scores = collect_spread_scores(G, n2v_seeds, BETA, GAMMA, RUNS)
method_scores["Node2Vec"] = scores
print(f"  Node2Vec: mean={np.mean(scores):.2f}, std={np.std(scores):.2f}")

# ── Shapiro-Wilk normality test + Bonferroni-corrected pairwise tests ─────────
normality_df, pairwise_df, bonferroni_alpha = run_significance_tests(method_scores, ALPHA)

print("\n" + "=" * 65)
print("Shapiro-Wilk Normality Test")
print("=" * 65)
print(f"{'Method':<15} {'W-stat':>10} {'p-value':>12} {'Normal (α=0.05)':>16}")
print("-" * 55)
for _, row in normality_df.iterrows():
    flag = "Yes" if row["normal"] else "No"
    print(f"{row['method']:<15} {row['w_stat']:>10.4f} {row['p_value']:>12.4f} {flag:>16}")

n_comparisons = len(pairwise_df)
print(f"\n{'=' * 65}")
print(f"Pairwise Tests — Bonferroni corrected α = {ALPHA}/{n_comparisons} = {bonferroni_alpha:.4f}")
print("=" * 65)
print(f"{'Pair':<30} {'Test':>12} {'statistic':>12} {'p-value':>12} {'Significant':>12}")
print("-" * 80)
for _, row in pairwise_df.iterrows():
    flag = "YES *" if row["significant"] else "no"
    pair_label = f"{row['method_1']} vs {row['method_2']}"
    print(f"{pair_label:<30} {row['test']:>12} {row['statistic']:>12.3f} {row['p_value']:>12.4f} {flag:>12}")

pairwise_results = pairwise_df.to_dict("records")

# ── Summary table ─────────────────────────────────────────────────────────────
print("\n" + "=" * 65)
print("Summary — Mean Spread per Method (ranked)")
print("=" * 65)
summary = pd.DataFrame({
    "Method": list(method_scores.keys()),
    "Mean Spread": [round(np.mean(s), 2) for s in method_scores.values()],
    "Std Dev":     [round(np.std(s), 2)  for s in method_scores.values()],
    "% Infected":  [round(100 * np.mean(s) / stats["nodes"], 2) for s in method_scores.values()],
}).sort_values("Mean Spread", ascending=False).reset_index(drop=True)
summary.index += 1
print(summary.to_string())

# ── Save results ──────────────────────────────────────────────────────────────
summary.to_csv("data/facebook_sir_summary.csv", index=False)
pd.DataFrame(pairwise_results).to_csv("data/facebook_significance_tests.csv", index=False)

raw_df = pd.DataFrame(method_scores)
raw_df.to_csv("data/facebook_sir_raw_scores.csv", index=False)

print("\nSaved:")
print("  data/facebook_sir_summary.csv")
print("  data/facebook_significance_tests.csv")
print("  data/facebook_sir_raw_scores.csv")
print("\nDone.")
