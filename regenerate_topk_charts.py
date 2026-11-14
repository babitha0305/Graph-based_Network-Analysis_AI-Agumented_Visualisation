"""
Regenerate the deterministic top-k SIR comparison chart and winner heatmap
(Figures 9-10 / Table 7 in the dissertation) without touching the
robustness-check outputs (Table 8), which use a different seeding
methodology and were the last thing multi_graph_analysis.py wrote to
05_sir_comparison.png / 06_winner_heatmap.png.
Run: python regenerate_topk_charts.py
Output: data/graphs/09_sir_comparison_topk.png, data/graphs/10_winner_heatmap_topk.png
"""

import time
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns

from multi_graph_analysis import build_graphs, CATEGORY_COLOURS, SIR_BETA, SIR_GAMMA, SIR_RUNS, SIR_K
from src.metrics import compute_all
from src.simulation import collect_spread_scores
from src.data_loader import graph_stats

METHODS = ["Pagerank", "Degree", "Closeness", "Betweenness"]
METHOD_COLOURS = {
    "Pagerank":    "#60A5FA",
    "Degree":      "#34D399",
    "Closeness":   "#F59E0B",
    "Betweenness": "#F87171",
}


def draw_sir_comparison(all_results, filename):
    cats = list(all_results.keys())
    n_cats, n_methods = len(cats), len(METHODS)
    n_cols = min(5, n_cats)
    n_rows = int(np.ceil(n_cats / n_cols))

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(2.8 * n_cols, 4.2 * n_rows), squeeze=False)
    fig.patch.set_facecolor("#0D1117")
    fig.suptitle("SIR Diffusion — Mean Spread by Method & Graph Category (deterministic top-k)",
                 fontsize=13, fontweight="bold", color="#E2E8F0", y=1.02)

    axes_flat = axes.flatten()
    for ax in axes_flat[n_cats:]:
        ax.axis("off")

    for ax, cat in zip(axes_flat, cats):
        df = all_results[cat]
        ax.set_facecolor("#161B22")
        ax.spines[:].set_color("#30363D")
        for i, method in enumerate(METHODS):
            row = df[df["method"] == method]
            mean, std = row["mean_spread"].values[0], row["std_spread"].values[0]
            ax.bar(i, mean, color=METHOD_COLOURS[method], alpha=0.85, width=0.6, zorder=3)
            ax.errorbar(i, mean, yerr=std, fmt="none", color="#E2E8F0", capsize=4, linewidth=1.5, zorder=4)
            ax.text(i, mean + std + (mean * 0.01), f"{mean:.0f}", ha="center", va="bottom",
                    fontsize=8, color="#E2E8F0")
        n_nodes = df.attrs.get("stats", {}).get("nodes", "")
        ax.set_title(f"{cat}\n({n_nodes} nodes)", fontsize=10, fontweight="bold",
                     color=CATEGORY_COLOURS.get(cat, "#E2E8F0"))
        ax.set_xticks(range(n_methods))
        ax.set_xticklabels(["PR", "Deg", "Close", "Betw"], fontsize=9, color="#8B949E")
        is_left = cats.index(cat) % n_cols == 0
        ax.set_ylabel("Mean nodes infected" if is_left else "", fontsize=9, color="#8B949E")
        ax.tick_params(colors="#8B949E")
        ax.grid(axis="y", color="#30363D", linewidth=0.5, zorder=0)

    patches = [mpatches.Patch(color=c, label=m) for m, c in METHOD_COLOURS.items()]
    fig.legend(handles=patches, loc="lower center", ncol=4, framealpha=0,
               labelcolor="#E2E8F0", fontsize=9, bbox_to_anchor=(0.5, -0.05))
    plt.tight_layout()
    plt.savefig(filename, dpi=150, bbox_inches="tight", facecolor="#0D1117")
    plt.close()
    print(f"Saved: {filename}")


def draw_winner_heatmap(all_results, all_stats_data, filename):
    cats = list(all_results.keys())
    matrix = []
    for cat in cats:
        df, stats = all_results[cat], all_stats_data[cat]
        row = [round(100 * df[df["method"] == m]["mean_spread"].values[0] / stats["nodes"], 1) for m in METHODS]
        matrix.append(row)

    fig, ax = plt.subplots(figsize=(8, 1.2 + 0.4 * len(cats)))
    fig.patch.set_facecolor("#0D1117")
    ax.set_facecolor("#0D1117")
    sns.heatmap(matrix, annot=True, fmt=".1f", annot_kws={"size": 11, "color": "white"},
                xticklabels=METHODS, yticklabels=cats, cmap="YlOrRd", ax=ax,
                linewidths=0.5, linecolor="#0D1117", cbar_kws={"label": "% Nodes Infected"})
    ax.set_title("% Network Infected — All Methods x All Graph Categories (deterministic top-k)",
                 fontsize=12, fontweight="bold", color="#E2E8F0", pad=12)
    ax.tick_params(colors="#E2E8F0")
    plt.tight_layout()
    plt.savefig(filename, dpi=150, bbox_inches="tight", facecolor="#0D1117")
    plt.close()
    print(f"Saved: {filename}")


def main():
    graphs = build_graphs()
    all_results, all_stats = {}, {}

    for cat, info in graphs.items():
        G = info["G"]
        stats = graph_stats(G)
        all_stats[cat] = stats
        k = min(SIR_K, G.number_of_nodes() // 5)
        approx = G.number_of_nodes() > 500
        t0 = time.time()
        metrics_df = compute_all(G, approximate_betweenness=approx)
        rows = []
        for metric in ["pagerank", "degree", "closeness", "betweenness"]:
            seeds = metrics_df.nlargest(k, metric)["node"].tolist()
            scores = collect_spread_scores(G, seeds, SIR_BETA, SIR_GAMMA, SIR_RUNS)
            rows.append({"method": metric.capitalize(),
                         "mean_spread": round(float(np.mean(scores)), 2),
                         "std_spread": round(float(np.std(scores)), 2)})
        df = pd.DataFrame(rows).sort_values("mean_spread", ascending=False).reset_index(drop=True)
        df.attrs["stats"] = stats
        all_results[cat] = df
        print(f"{cat}: done in {time.time()-t0:.1f}s")
        print(df.to_string(index=False))

    draw_sir_comparison(all_results, "data/graphs/09_sir_comparison_topk.png")
    draw_winner_heatmap(all_results, all_stats, "data/graphs/10_winner_heatmap_topk.png")


if __name__ == "__main__":
    main()
