"""
Improved Influence Maximisation — beyond classical top-k selection.
Three novel methods: K-Core, Community-Aware, Hybrid Composite.
Lower beta (0.05) to make differences meaningful.
Run: python improved_analysis.py
"""

import matplotlib
matplotlib.use("Agg")

import os
import time
import numpy as np
import pandas as pd
import networkx as nx
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from itertools import combinations
from scipy.stats import ttest_ind

from src.data_loader import load_from_csv, graph_stats
from src.metrics import compute_all
from src.simulation import sir_single_run, collect_spread_scores
from src.embeddings import train_node2vec

os.makedirs("data/graphs", exist_ok=True)

# ── Lower beta to show meaningful differences ──────────────────────────────────
BETA      = 0.05
GAMMA     = 0.05
SEED_K    = 10
RUNS      = 100
ALPHA     = 0.05

plt.rcParams.update({
    "figure.facecolor": "#0D1117",
    "axes.facecolor":   "#161B22",
    "text.color":       "#E2E8F0",
    "axes.labelcolor":  "#E2E8F0",
    "xtick.color":      "#8B949E",
    "ytick.color":      "#8B949E",
    "grid.color":       "#30363D",
})

# ── Seed selection methods ─────────────────────────────────────────────────────

def seeds_classical(metrics_df, metric, k):
    return metrics_df.nlargest(k, metric)["node"].tolist()


def seeds_kcore(G, k):
    """K-Core decomposition — pick top-k nodes from the innermost core."""
    core = nx.core_number(G)
    sorted_nodes = sorted(core, key=core.get, reverse=True)
    return sorted_nodes[:k]


def seeds_community_aware(G, metrics_df, k):
    """Louvain community detection — spread seeds across communities."""
    try:
        from networkx.algorithms.community import louvain_communities
        communities = louvain_communities(G, seed=42)
    except Exception:
        # Fallback to greedy modularity
        from networkx.algorithms.community import greedy_modularity_communities
        communities = list(greedy_modularity_communities(G))

    # Sort communities by size (largest first)
    communities = sorted(communities, key=len, reverse=True)

    seeds = []
    comm_idx = 0
    while len(seeds) < k:
        comm = list(communities[comm_idx % len(communities)])
        # Pick the highest-degree node from this community not already selected
        sub = {n: metrics_df[metrics_df["node"] == n]["degree"].values[0]
               for n in comm
               if n not in seeds and not metrics_df[metrics_df["node"] == n].empty}
        if sub:
            best_node = max(sub, key=sub.get)
            seeds.append(best_node)
        comm_idx += 1
        if comm_idx > k * len(communities):
            break

    return seeds[:k]


def seeds_hybrid(metrics_df, k):
    """Hybrid composite — equal-weight combination of all 4 metrics."""
    df = metrics_df.copy()
    for col in ["degree", "betweenness", "closeness", "pagerank"]:
        mn, mx = df[col].min(), df[col].max()
        df[col] = (df[col] - mn) / (mx - mn + 1e-9)
    df["hybrid"] = df[["degree", "betweenness", "closeness", "pagerank"]].mean(axis=1)
    return df.nlargest(k, "hybrid")["node"].tolist()


def train_and_get_embeddings(G, cache_path=None):
    """Train Node2Vec or load cached embeddings."""
    if cache_path and os.path.exists(cache_path):
        print(f"    Loading cached embeddings from {cache_path}")
        df = pd.read_csv(cache_path, index_col=0)
        return {int(n): np.array(row) for n, row in df.iterrows()}
    print("    Training Node2Vec (this takes a few minutes)...")
    embeddings = train_node2vec(G, num_walks=100, walk_length=20)
    if cache_path:
        df = pd.DataFrame(embeddings).T
        df.to_csv(cache_path)
        print(f"    Embeddings saved to {cache_path}")
    return embeddings


def seeds_node2vec_norm(embeddings, k):
    """Original approach — top-k by embedding vector magnitude (norm)."""
    norms = {node: float(np.linalg.norm(vec)) for node, vec in embeddings.items()}
    return sorted(norms, key=norms.get, reverse=True)[:k]


def seeds_node2vec_centroid(embeddings, k):
    """Improved approach — top-k nodes closest to the mean embedding (centroid).
    These nodes occupy the most central position in the structural embedding space."""
    nodes  = list(embeddings.keys())
    matrix = np.array([embeddings[n] for n in nodes])
    centroid = matrix.mean(axis=0)
    dists = {node: float(np.linalg.norm(embeddings[node] - centroid))
             for node in nodes}
    # Closest to centroid = most structurally central
    return sorted(dists, key=dists.get)[:k]


# ── Run all methods ────────────────────────────────────────────────────────────

def run_all_methods(G, metrics_df, k, beta, gamma, runs, embeddings=None):
    methods = {
        "Degree":      seeds_classical(metrics_df, "degree", k),
        "Betweenness": seeds_classical(metrics_df, "betweenness", k),
        "Closeness":   seeds_classical(metrics_df, "closeness", k),
        "PageRank":    seeds_classical(metrics_df, "pagerank", k),
        "K-Core":      seeds_kcore(G, k),
        "Community":   seeds_community_aware(G, metrics_df, k),
        "Hybrid":      seeds_hybrid(metrics_df, k),
    }
    if embeddings:
        methods["N2V-Norm"]     = seeds_node2vec_norm(embeddings, k)
        methods["N2V-Centroid"] = seeds_node2vec_centroid(embeddings, k)

    results = {}
    for name, seeds in methods.items():
        print(f"    Running {name} (seeds: {seeds[:3]}...)")
        scores = collect_spread_scores(G, seeds, beta, gamma, runs)
        results[name] = {
            "seeds":  seeds,
            "scores": scores,
            "mean":   round(float(np.mean(scores)), 2),
            "std":    round(float(np.std(scores)), 2),
        }
    return results


# ── Significance testing ───────────────────────────────────────────────────────

def significance_tests(results, n_nodes, alpha=0.05):
    names = list(results.keys())
    pairs = list(combinations(names, 2))
    bonferroni = alpha / len(pairs)
    rows = []
    for m1, m2 in pairs:
        s1 = results[m1]["scores"]
        s2 = results[m2]["scores"]
        stat, p = ttest_ind(s1, s2)
        rows.append({
            "Method A":   m1,
            "Method B":   m2,
            "Mean A":     results[m1]["mean"],
            "Mean B":     results[m2]["mean"],
            "t-stat":     round(stat, 3),
            "p-value":    round(p, 5),
            "Significant": "YES *" if p < bonferroni else "no",
        })
    return pd.DataFrame(rows), bonferroni


# ── Visualisation ──────────────────────────────────────────────────────────────

METHOD_COLOURS = {
    "Degree":        "#60A5FA",
    "Betweenness":   "#F87171",
    "Closeness":     "#F59E0B",
    "PageRank":      "#A78BFA",
    "K-Core":        "#34D399",
    "Community":     "#FB7185",
    "Hybrid":        "#FBBF24",
    "N2V-Norm":      "#94A3B8",
    "N2V-Centroid":  "#2DD4BF",
}

def draw_comparison_bar(results, n_nodes, title, filename):
    names  = list(results.keys())
    means  = [results[n]["mean"] for n in names]
    stds   = [results[n]["std"]  for n in names]
    colours = [METHOD_COLOURS.get(n, "#8B949E") for n in names]

    fig, ax = plt.subplots(figsize=(11, 5.5))
    fig.patch.set_facecolor("#0D1117")
    ax.set_facecolor("#161B22")

    bars = ax.bar(names, means, color=colours, alpha=0.88, width=0.6, zorder=3)
    ax.errorbar(names, means, yerr=stds, fmt="none",
                color="#E2E8F0", capsize=5, linewidth=1.5, zorder=4)

    for bar, mean, std in zip(bars, means, stds):
        pct = 100 * mean / n_nodes
        ax.text(bar.get_x() + bar.get_width() / 2,
                mean + std + n_nodes * 0.005,
                f"{mean:.0f}\n({pct:.1f}%)",
                ha="center", va="bottom", fontsize=9, color="#E2E8F0")

    # Highlight best bar
    best_idx = np.argmax(means)
    bars[best_idx].set_edgecolor("#FBBF24")
    bars[best_idx].set_linewidth(2.5)

    ax.set_title(title, fontsize=13, fontweight="bold",
                 color="#E2E8F0", pad=14)
    ax.set_ylabel("Mean Nodes Infected", fontsize=10, color="#8B949E")
    ax.set_xlabel("Method", fontsize=10, color="#8B949E")
    ax.tick_params(colors="#8B949E", labelsize=9)
    ax.spines[:].set_color("#30363D")
    ax.grid(axis="y", color="#30363D", linewidth=0.5, zorder=0)
    ax.set_ylim(0, n_nodes * 1.12)

    # Legend — classical vs novel
    classic_patch = mpatches.Patch(color="#60A5FA", label="Classical metrics")
    novel_patch   = mpatches.Patch(color="#34D399", label="Novel methods (this project)")
    ax.legend(handles=[classic_patch, novel_patch],
              framealpha=0.1, labelcolor="#E2E8F0", fontsize=9,
              loc="lower right")

    plt.tight_layout()
    plt.savefig(filename, dpi=150, bbox_inches="tight", facecolor="#0D1117")
    plt.close()
    print(f"  Saved: {filename}")


def draw_spread_distribution(results, filename):
    fig, ax = plt.subplots(figsize=(11, 5))
    fig.patch.set_facecolor("#0D1117")
    ax.set_facecolor("#161B22")

    for name, info in results.items():
        ax.hist(info["scores"], bins=20, alpha=0.55,
                color=METHOD_COLOURS.get(name, "#8B949E"),
                label=name, edgecolor="none")

    ax.set_title("SIR Spread Distribution — All Methods",
                 fontsize=13, fontweight="bold", color="#E2E8F0", pad=14)
    ax.set_xlabel("Nodes Infected per Run", fontsize=10, color="#8B949E")
    ax.set_ylabel("Frequency", fontsize=10, color="#8B949E")
    ax.tick_params(colors="#8B949E")
    ax.spines[:].set_color("#30363D")
    ax.grid(color="#30363D", linewidth=0.5, zorder=0)
    ax.legend(framealpha=0.1, labelcolor="#E2E8F0", fontsize=9)

    plt.tight_layout()
    plt.savefig(filename, dpi=150, bbox_inches="tight", facecolor="#0D1117")
    plt.close()
    print(f"  Saved: {filename}")


# ── Main ───────────────────────────────────────────────────────────────────────

def run_on_graph(label, G, metrics_df):
    stats = graph_stats(G)
    n     = stats["nodes"]

    print(f"\n{'='*65}")
    print(f"  {label} — {n} nodes, {stats['edges']} edges, density={stats['density']}")
    print(f"  β={BETA}, γ={GAMMA}, k={SEED_K}, runs={RUNS}")
    print(f"{'='*65}")

    slug = label.lower().replace(" ", "_").replace("(","").replace(")","").replace(",","")
    cache = f"data/graphs/{slug}_embeddings.csv"
    embeddings = train_and_get_embeddings(G, cache_path=cache)

    t0 = time.time()
    results = run_all_methods(G, metrics_df, SEED_K, BETA, GAMMA, RUNS, embeddings=embeddings)
    print(f"  Done in {time.time()-t0:.1f}s")

    # Print ranked results
    ranked = sorted(results.items(), key=lambda x: x[1]["mean"], reverse=True)
    print(f"\n  {'Method':<14} {'Mean':>8} {'Std':>8} {'%':>8}")
    print(f"  {'-'*42}")
    for name, info in ranked:
        pct = 100 * info["mean"] / n
        marker = " ← BEST" if name == ranked[0][0] else ""
        print(f"  {name:<14} {info['mean']:>8.2f} {info['std']:>8.2f} {pct:>7.1f}%{marker}")

    # Statistical tests
    sig_df, bonferroni = significance_tests(results, n, ALPHA)
    sig_pairs = sig_df[sig_df["Significant"] == "YES *"]
    print(f"\n  Significant pairs (Bonferroni α={bonferroni:.4f}):")
    if sig_pairs.empty:
        print("  None — differences may not be statistically significant")
    else:
        for _, row in sig_pairs.iterrows():
            print(f"  {row['Method A']} vs {row['Method B']}: p={row['p-value']}")

    # Save charts
    slug = label.lower().replace(" ", "_").replace("(", "").replace(")", "")
    draw_comparison_bar(
        results, n,
        f"SIR Spread Comparison — {label} (β={BETA}, k={SEED_K})",
        f"data/graphs/{slug}_improved_comparison.png"
    )
    draw_spread_distribution(
        results,
        f"data/graphs/{slug}_spread_distribution.png"
    )

    # Save CSV
    rows = []
    for name, info in results.items():
        rows.append({
            "graph":   label,
            "method":  name,
            "mean":    info["mean"],
            "std":     info["std"],
            "pct":     round(100 * info["mean"] / n, 2),
            "seeds":   str(info["seeds"]),
        })
    return pd.DataFrame(rows), sig_df


def main():
    print("=" * 65)
    print("Improved Influence Maximisation Analysis")
    print(f"β={BETA} (lower = more meaningful differences)")
    print("=" * 65)

    # ── Karate Club ──
    print("\n[1] Loading Karate Club...")
    G1 = nx.karate_club_graph()
    m1 = compute_all(G1)
    res1, sig1 = run_on_graph("Karate Club (34 nodes)", G1, m1)

    # ── Facebook ──
    print("\n[2] Loading Facebook network...")
    G2 = load_from_csv("data/facebook.csv")
    print("    Computing metrics (approximate betweenness)...")
    m2 = pd.read_csv("data/facebook_metrics.csv") \
        if os.path.exists("data/facebook_metrics.csv") \
        else compute_all(G2, approximate_betweenness=True)
    res2, sig2 = run_on_graph("Facebook (4039 nodes)", G2, m2)

    # ── Save all results ──
    all_results = pd.concat([res1, res2], ignore_index=True)
    all_results.to_csv("data/graphs/improved_results.csv", index=False)
    sig1.to_csv("data/graphs/karate_significance.csv", index=False)
    sig2.to_csv("data/graphs/facebook_significance.csv", index=False)

    print("\n" + "=" * 65)
    print("SUMMARY — Best method per graph")
    print("=" * 65)
    for graph in all_results["graph"].unique():
        sub  = all_results[all_results["graph"] == graph]
        best = sub.loc[sub["mean"].idxmax()]
        print(f"  {graph}: {best['method']} → {best['mean']:.0f} nodes ({best['pct']}%)")

    print("\nImages saved to data/graphs/")
    print("  *_improved_comparison.png  — bar chart all 7 methods")
    print("  *_spread_distribution.png  — histogram of spread distributions")
    print("  improved_results.csv       — full results table")


if __name__ == "__main__":
    main()
