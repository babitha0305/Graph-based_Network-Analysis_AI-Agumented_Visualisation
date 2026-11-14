"""
Phase 7 — Full comparative analysis on the Stanford SNAP Facebook ego-network.
Run once: python analyse.py
Results are saved to data/ and printed as a summary table.
"""

import time
import pandas as pd
import networkx as nx

from src.data_loader import load_from_csv, graph_stats
from src.metrics import compute_all
from src.simulation import compare_all_metrics
from src.embeddings import train_node2vec, top_nodes_by_embedding

FACEBOOK_CSV = "data/facebook.csv"
SEED_K       = 10
BETA         = 0.1
GAMMA        = 0.05
SIR_RUNS     = 100

print("=" * 60)
print("Phase 7 — Facebook Network Analysis")
print("=" * 60)

# ── Load graph ────────────────────────────────────────────────────────────────
print("\n[1/4] Loading graph...")
G = load_from_csv(FACEBOOK_CSV)
stats = graph_stats(G)
print(f"      Nodes: {stats['nodes']}  |  Edges: {stats['edges']}")
print(f"      Density: {stats['density']}  |  Avg degree: {stats['avg_degree']}")
print(f"      Max degree: {stats['max_degree']}  |  Connected: {stats['is_connected']}")

# ── Compute metrics ───────────────────────────────────────────────────────────
print("\n[2/4] Computing centrality metrics (approximate betweenness k=500)...")
t0 = time.time()
metrics_df = compute_all(G, approximate_betweenness=True)
metrics_df.to_csv("data/facebook_metrics.csv", index=False)
print(f"      Done in {time.time() - t0:.1f}s  →  saved to data/facebook_metrics.csv")

print("\n      Top 10 nodes by each metric:")
for m in ["degree", "betweenness", "closeness", "pagerank"]:
    top = metrics_df.nlargest(10, m)["node"].tolist()
    print(f"      {m:12s}: {top}")

# ── Node2Vec ──────────────────────────────────────────────────────────────────
print("\n[3/4] Training Node2Vec (200 walks × length 30)...")
t0 = time.time()
embeddings = train_node2vec(G, num_walks=200, walk_length=30)
n2v_seeds = top_nodes_by_embedding(embeddings, k=SEED_K)
print(f"      Done in {time.time() - t0:.1f}s")
print(f"      Top {SEED_K} nodes by Node2Vec: {n2v_seeds}")

# ── SIR Simulation ────────────────────────────────────────────────────────────
print(f"\n[4/4] Running SIR simulation ({SIR_RUNS} Monte Carlo runs, β={BETA}, γ={GAMMA}, k={SEED_K})...")
print("      This may take several minutes...")
t0 = time.time()
sim_results = compare_all_metrics(
    G, metrics_df,
    k=SEED_K,
    beta=BETA,
    gamma=GAMMA,
    runs=SIR_RUNS,
    node2vec_seeds=n2v_seeds,
)
sim_results.to_csv("data/facebook_sir_results.csv", index=False)
print(f"      Done in {time.time() - t0:.1f}s  →  saved to data/facebook_sir_results.csv")

# ── Summary ───────────────────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("RESULTS — SIR Spread Comparison")
print("=" * 60)
print(sim_results.to_string(index=False))

winner = sim_results.iloc[0]["method"]
best   = sim_results.iloc[0]["mean_spread"]
pct    = round(100 * best / stats["nodes"], 1)
print(f"\nBest method: {winner}  →  {best} / {stats['nodes']} nodes infected ({pct}%)")
print("\nAnalysis complete. Load results in the dashboard via the CSV files in data/")
