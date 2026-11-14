"""
Multi-Graph Evaluation — 10 graph categories across size, diameter,
degree distribution, community structure, and clustering.
Generates graph visualisations and SIR comparison across all categories.
Run: python multi_graph_analysis.py
Output: data/graphs/  (PNG images + results CSV)
"""

import os
import random
import time
import numpy as np
import pandas as pd
import networkx as nx
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns

from src.data_loader import load_from_csv, graph_stats
from src.metrics import compute_all
from src.simulation import collect_weighted_spread_scores, sir_single_run
from src.significance import run_significance_tests

# ── Output folder ──────────────────────────────────────────────────────────────
os.makedirs("data/graphs", exist_ok=True)

SIR_BETA  = 0.05
SIR_GAMMA = 0.05
SIR_K     = 10
SIR_RUNS  = 100
ALPHA     = 0.05

plt.rcParams.update({
    "figure.facecolor": "#0D1117",
    "axes.facecolor":   "#161B22",
    "axes.edgecolor":   "#30363D",
    "text.color":       "#E2E8F0",
    "axes.labelcolor":  "#E2E8F0",
    "xtick.color":      "#8B949E",
    "ytick.color":      "#8B949E",
    "grid.color":       "#30363D",
    "font.family":      "sans-serif",
})

CATEGORY_COLOURS = {
    "Small Sparse":     "#60A5FA",
    "Large Sparse":     "#34D399",
    "Small Diameter":   "#F59E0B",
    "Large Diameter":   "#F87171",
    "Power-Law Degree": "#A78BFA",
    "Regular Degree":   "#FB7185",
    "Modular":          "#2DD4BF",
    "Non-Modular":      "#94A3B8",
    "High Clustering":  "#FBBF24",
    "Low Clustering":   "#818CF8",
}

# Same node count / avg degree across each synthetic pair, so the only thing
# that actually differs between them is the one property we're testing.
SYN_N       = 300
SYN_AVG_DEG = 8

# ── Graph definitions ──────────────────────────────────────────────────────────
def build_graphs():
    graphs = {}

    # 1. Small Sparse — Karate Club
    G1 = nx.karate_club_graph()
    graphs["Small Sparse"] = {
        "G": G1,
        "name": "Small Sparse\n(Karate Club)",
        "short": "Karate Club",
        "type": "Real — Zachary's Karate Club (1977)",
        "colour": CATEGORY_COLOURS["Small Sparse"],
    }

    # 2. Large Sparse — Facebook ego-network
    print("Loading Facebook network...")
    G2 = load_from_csv("data/facebook.csv")
    graphs["Large Sparse"] = {
        "G": G2,
        "name": "Large Sparse\n(Facebook)",
        "short": "Facebook",
        "type": "Real — Stanford SNAP Facebook Ego-Network",
        "colour": CATEGORY_COLOURS["Large Sparse"],
    }

    # 3. Small Diameter — Watts-Strogatz, fully rewired (p=1 -> random-like, short paths)
    G3 = nx.watts_strogatz_graph(n=SYN_N, k=SYN_AVG_DEG, p=1.0, seed=42)
    graphs["Small Diameter"] = {
        "G": G3,
        "name": "Small Diameter\n(Watts-Strogatz, p=1)",
        "short": "WS(300,8,p=1)",
        "type": "Synthetic — Watts-Strogatz fully rewired (short paths)",
        "colour": CATEGORY_COLOURS["Small Diameter"],
    }

    # 4. Large Diameter — ring lattice (p=0 -> no shortcuts, long paths)
    G4 = nx.watts_strogatz_graph(n=SYN_N, k=SYN_AVG_DEG, p=0.0, seed=42)
    graphs["Large Diameter"] = {
        "G": G4,
        "name": "Large Diameter\n(Ring Lattice)",
        "short": "WS(300,8,p=0)",
        "type": "Synthetic — Watts-Strogatz ring lattice (long paths)",
        "colour": CATEGORY_COLOURS["Large Diameter"],
    }

    # 5. Power-Law Degree — Barabási–Albert (scale-free, hub-dominated)
    G5 = nx.barabasi_albert_graph(n=SYN_N, m=SYN_AVG_DEG // 2, seed=42)
    graphs["Power-Law Degree"] = {
        "G": G5,
        "name": "Power-Law Degree\n(Barabási–Albert)",
        "short": "BA(300,4)",
        "type": "Synthetic — Barabási–Albert scale-free",
        "colour": CATEGORY_COLOURS["Power-Law Degree"],
    }

    # 6. Regular Degree — every node has the same degree, no hubs
    G6 = nx.random_regular_graph(d=SYN_AVG_DEG, n=SYN_N, seed=42)
    graphs["Regular Degree"] = {
        "G": G6,
        "name": "Regular Degree\n(Random Regular)",
        "short": "Reg(300,d=8)",
        "type": "Synthetic — random regular graph (uniform degree)",
        "colour": CATEGORY_COLOURS["Regular Degree"],
    }

    # 7. Modular — stochastic block model, 4 clear communities
    sizes = [SYN_N // 4] * 4
    p_in, p_out = 0.10, 0.005
    probs = [[p_in if i == j else p_out for j in range(4)] for i in range(4)]
    G7 = nx.stochastic_block_model(sizes, probs, seed=42)
    graphs["Modular"] = {
        "G": G7,
        "name": "Modular\n(Stochastic Block Model)",
        "short": "SBM(4 blocks)",
        "type": "Synthetic — stochastic block model (clear communities)",
        "colour": CATEGORY_COLOURS["Modular"],
    }

    # 8. Non-Modular — Erdős–Rényi control, matched average degree, no community structure
    p_er = SYN_AVG_DEG / (SYN_N - 1)
    G8 = nx.erdos_renyi_graph(n=SYN_N, p=p_er, seed=1)
    graphs["Non-Modular"] = {
        "G": G8,
        "name": "Non-Modular\n(Erdős–Rényi)",
        "short": "ER(300,p)",
        "type": "Synthetic — Erdős–Rényi control (no community structure)",
        "colour": CATEGORY_COLOURS["Non-Modular"],
    }

    # 9. High Clustering — Watts-Strogatz with light rewiring, strong triadic closure
    G9 = nx.watts_strogatz_graph(n=SYN_N, k=SYN_AVG_DEG, p=0.05, seed=42)
    graphs["High Clustering"] = {
        "G": G9,
        "name": "High Clustering\n(Watts-Strogatz, p=0.05)",
        "short": "WS(300,8,p=.05)",
        "type": "Synthetic — Watts-Strogatz small-world (high clustering)",
        "colour": CATEGORY_COLOURS["High Clustering"],
    }

    # 10. Low Clustering — Erdős–Rényi control, matched average degree
    G10 = nx.erdos_renyi_graph(n=SYN_N, p=p_er, seed=2)
    graphs["Low Clustering"] = {
        "G": G10,
        "name": "Low Clustering\n(Erdős–Rényi)",
        "short": "ER(300,p)",
        "type": "Synthetic — Erdős–Rényi control (low clustering)",
        "colour": CATEGORY_COLOURS["Low Clustering"],
    }

    return graphs


# ── Draw individual graph ──────────────────────────────────────────────────────
def draw_graph(G, title, colour, filename, max_nodes=300):
    fig, ax = plt.subplots(figsize=(8, 8))
    fig.patch.set_facecolor("#0D1117")
    ax.set_facecolor("#0D1117")

    # For large graphs, sample a subgraph around the highest-degree nodes
    if G.number_of_nodes() > max_nodes:
        top_nodes = sorted(G.degree(), key=lambda x: x[1], reverse=True)[:max_nodes]
        top_ids = [n for n, _ in top_nodes]
        G_draw = G.subgraph(top_ids).copy()
        subtitle = f"(showing top {max_nodes} nodes by degree)"
    else:
        G_draw = G
        subtitle = ""

    degree = dict(G_draw.degree())
    max_d  = max(degree.values()) if degree else 1
    node_sizes  = [50 + 800 * (degree[n] / max_d) for n in G_draw.nodes()]
    node_alphas = [0.4 + 0.6 * (degree[n] / max_d) for n in G_draw.nodes()]

    pos = nx.spring_layout(G_draw, seed=42, k=1.5 / np.sqrt(G_draw.number_of_nodes()))

    # Edges
    nx.draw_networkx_edges(G_draw, pos, ax=ax,
                           edge_color="#30363D", alpha=0.4, width=0.5)

    # Nodes
    node_colours = [colour] * G_draw.number_of_nodes()
    nx.draw_networkx_nodes(G_draw, pos, ax=ax,
                           node_size=node_sizes,
                           node_color=node_colours,
                           alpha=0.85)

    # Labels only for small graphs
    if G_draw.number_of_nodes() <= 50:
        nx.draw_networkx_labels(G_draw, pos, ax=ax,
                                font_size=7, font_color="#E2E8F0")

    ax.set_title(title, fontsize=14, fontweight="bold",
                 color="#E2E8F0", pad=12)
    if subtitle:
        ax.text(0.5, -0.02, subtitle, transform=ax.transAxes,
                ha="center", fontsize=9, color="#8B949E")
    ax.axis("off")
    plt.tight_layout()
    plt.savefig(filename, dpi=150, bbox_inches="tight",
                facecolor="#0D1117")
    plt.close()
    print(f"      Saved: {filename}")


# ── Draw stats overview ────────────────────────────────────────────────────────
def draw_stats_table(all_stats, filename):
    fig, ax = plt.subplots(figsize=(11, 1.2 + 0.4 * len(all_stats)))
    fig.patch.set_facecolor("#0D1117")
    ax.set_facecolor("#0D1117")
    ax.axis("off")

    cols = ["Category", "Graph", "Nodes", "Edges", "Density", "Avg Degree",
            "Diameter", "Avg Clustering"]
    rows = []
    for cat, s in all_stats.items():
        rows.append([
            cat,
            s["short"],
            f"{s['nodes']:,}",
            f"{s['edges']:,}",
            f"{s['density']:.4f}",
            f"{s['avg_degree']:.2f}",
            f"{s['diameter']:,}",
            f"{s['avg_clustering']:.3f}",
        ])

    table = ax.table(cellText=rows, colLabels=cols,
                     loc="center", cellLoc="center")
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1, 2.2)

    for (r, c), cell in table.get_celld().items():
        cell.set_facecolor("#161B22" if r > 0 else "#1D4ED8")
        cell.set_text_props(color="#E2E8F0" if r > 0 else "white",
                            fontweight="bold" if r == 0 else "normal")
        cell.set_edgecolor("#30363D")

    ax.set_title("Graph Category Overview", fontsize=13,
                 fontweight="bold", color="#E2E8F0", pad=16)
    plt.tight_layout()
    plt.savefig(filename, dpi=150, bbox_inches="tight",
                facecolor="#0D1117")
    plt.close()
    print(f"      Saved: {filename}")


# ── Draw SIR comparison ────────────────────────────────────────────────────────
def draw_sir_comparison(all_results, filename):
    methods   = ["Pagerank", "Degree", "Closeness", "Betweenness", "Random"]
    method_colours = {
        "Pagerank":    "#60A5FA",
        "Degree":      "#34D399",
        "Closeness":   "#F59E0B",
        "Betweenness": "#F87171",
        "Random":      "#8B949E",
    }
    cats = list(all_results.keys())
    n_cats    = len(cats)
    n_methods = len(methods)

    n_cols = min(5, n_cats)
    n_rows = int(np.ceil(n_cats / n_cols))

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(2.8 * n_cols, 4.2 * n_rows),
                              sharey=False, squeeze=False)
    fig.patch.set_facecolor("#0D1117")
    fig.suptitle("SIR Diffusion — Mean Spread by Method & Graph Category",
                 fontsize=13, fontweight="bold", color="#E2E8F0", y=1.02)

    axes_flat = axes.flatten()
    for ax in axes_flat[n_cats:]:
        ax.axis("off")

    for ax, cat in zip(axes_flat, cats):
        df = all_results[cat]
        ax.set_facecolor("#161B22")
        ax.spines[:].set_color("#30363D")

        for i, method in enumerate(methods):
            row = df[df["method"].str.lower() == method.lower()]
            if row.empty:
                continue
            mean = row["mean_spread"].values[0]
            std  = row["std_spread"].values[0]
            bar = ax.bar(i, mean, color=method_colours[method],
                         alpha=0.85, width=0.6, zorder=3)
            ax.errorbar(i, mean, yerr=std, fmt="none",
                        color="#E2E8F0", capsize=4, linewidth=1.5, zorder=4)
            ax.text(i, mean + std + (mean * 0.01), f"{mean:.0f}",
                    ha="center", va="bottom", fontsize=8,
                    color="#E2E8F0")

        stats = all_results[cat].attrs.get("stats", {})
        n_nodes = stats.get("nodes", "")
        ax.set_title(f"{cat}\n({n_nodes} nodes)",
                     fontsize=10, fontweight="bold",
                     color=CATEGORY_COLOURS.get(cat, "#E2E8F0"))
        ax.set_xticks(range(n_methods))
        ax.set_xticklabels(["PR", "Deg", "Close", "Betw", "Rand"],
                           fontsize=9, color="#8B949E")
        is_left_col = cats.index(cat) % n_cols == 0
        ax.set_ylabel("Mean nodes infected" if is_left_col else "",
                      fontsize=9, color="#8B949E")
        ax.tick_params(colors="#8B949E")
        ax.grid(axis="y", color="#30363D", linewidth=0.5, zorder=0)

    patches = [mpatches.Patch(color=c, label=m)
               for m, c in method_colours.items()]
    fig.legend(handles=patches, loc="lower center", ncol=4,
               framealpha=0, labelcolor="#E2E8F0", fontsize=9,
               bbox_to_anchor=(0.5, -0.08))

    plt.tight_layout()
    plt.savefig(filename, dpi=150, bbox_inches="tight",
                facecolor="#0D1117")
    plt.close()
    print(f"      Saved: {filename}")


# ── Draw heatmap of winners ────────────────────────────────────────────────────
def draw_winner_heatmap(all_results, all_stats_data, filename):
    methods = ["Pagerank", "Degree", "Closeness", "Betweenness", "Random"]
    cats    = list(all_results.keys())

    matrix = []
    for cat in cats:
        df = all_results[cat]
        stats = all_stats_data[cat]
        row = []
        for method in methods:
            r = df[df["method"].str.lower() == method.lower()]
            if r.empty:
                row.append(0)
            else:
                pct = 100 * r["mean_spread"].values[0] / stats["nodes"]
                row.append(round(pct, 1))
        matrix.append(row)

    fig, ax = plt.subplots(figsize=(8, 1.2 + 0.4 * len(cats)))
    fig.patch.set_facecolor("#0D1117")
    ax.set_facecolor("#0D1117")

    sns.heatmap(
        matrix,
        annot=True, fmt=".1f", annot_kws={"size": 11, "color": "white"},
        xticklabels=methods, yticklabels=cats,
        cmap="YlOrRd", ax=ax,
        linewidths=0.5, linecolor="#0D1117",
        cbar_kws={"label": "% Nodes Infected"},
    )
    ax.set_title("% Network Infected — All Methods × All Graph Categories",
                 fontsize=12, fontweight="bold", color="#E2E8F0", pad=12)
    ax.tick_params(colors="#E2E8F0")
    plt.tight_layout()
    plt.savefig(filename, dpi=150, bbox_inches="tight",
                facecolor="#0D1117")
    plt.close()
    print(f"      Saved: {filename}")


# ── Main ───────────────────────────────────────────────────────────────────────
def main():
    print("=" * 65)
    print("Multi-Graph Evaluation — 10 Categories")
    print("=" * 65)

    graphs = build_graphs()

    all_stats_data = {}
    all_results    = {}
    summary_rows   = []

    for cat, info in graphs.items():
        G      = info["G"]
        colour = info["colour"]
        short  = info["short"]
        stats  = graph_stats(G)
        all_stats_data[cat] = {**stats, "short": short}

        density_v2 = G.number_of_edges() / (G.number_of_nodes() ** 2)

        print(f"\n{'─'*65}")
        print(f"  {cat} — {short}")
        print(f"  Nodes: {stats['nodes']:,}  |  Edges: {stats['edges']:,}")
        print(f"  Density (E/V²): {density_v2:.5f}  |  Avg degree: {stats['avg_degree']:.2f}")
        print(f"  Diameter: {stats['diameter']}  |  Avg clustering: {stats['avg_clustering']:.3f}")

        # Draw graph image
        img_path = f"data/graphs/{cat.replace(' ', '_').lower()}_graph.png"
        print(f"\n  Drawing graph...")
        draw_graph(G, info["name"], colour, img_path)

        # Compute metrics
        print(f"  Computing metrics...")
        approx = G.number_of_nodes() > 500
        t0 = time.time()
        metrics_df = compute_all(G, approximate_betweenness=approx)
        print(f"  Metrics done in {time.time()-t0:.1f}s")

        # Keep the raw per-run scores, not just mean/std. We need them for
        # the significance tests below, and we want those tests run on THIS
        # exact run, not some earlier sibling run with different numbers.
        k = min(SIR_K, G.number_of_nodes() // 5)
        print(f"  Running SIR (k={k}, {SIR_RUNS} runs: 10 weighted-random seed sets x "
              f"{SIR_RUNS // 10} runs each per classical metric)...")
        t0 = time.time()
        # Each metric gets 10 different weighted-random seed sets, not one
        # fixed top-k pick. We learned the hard way that a single top-k set
        # can be a trap: on a symmetric graph like a ring lattice, every node
        # scores about the same, so "top-k" just grabs whichever nodes happen
        # to sort first, usually a clump of neighbours, not a real signal.
        classical = ["degree", "betweenness", "closeness", "pagerank"]
        method_scores = {}
        for metric in classical:
            method_scores[metric.capitalize()] = collect_weighted_spread_scores(
                G, metrics_df, metric, k, SIR_BETA, SIR_GAMMA, SIR_RUNS, n_seed_sets=10
            )

        # Random baseline. Note we redraw the k-node set every run instead of
        # reusing one fixed random set 100 times. Otherwise we'd just be
        # measuring how lucky that one draw got, not what random seeding
        # actually looks like on average.
        all_nodes = list(G.nodes())
        method_scores["Random"] = [
            sir_single_run(G, random.sample(all_nodes, k), SIR_BETA, SIR_GAMMA)
            for _ in range(SIR_RUNS)
        ]

        def _ci95(scores):
            n = len(scores)
            margin = 1.96 * float(np.std(scores, ddof=1)) / np.sqrt(n)
            mean = float(np.mean(scores))
            return mean - margin, mean + margin

        sim_df = pd.DataFrame([
            {
                "method": m,
                "mean_spread": round(float(np.mean(s)), 2),
                "std_spread": round(float(np.std(s)), 2),
                "min_spread": int(np.min(s)),
                "max_spread": int(np.max(s)),
                "ci95_lower": round(_ci95(s)[0], 2),
                "ci95_upper": round(_ci95(s)[1], 2),
            }
            for m, s in method_scores.items()
        ]).sort_values("mean_spread", ascending=False).reset_index(drop=True)
        sim_df.index += 1
        sim_df.attrs["stats"] = stats
        all_results[cat] = sim_df
        print(f"  SIR done in {time.time()-t0:.1f}s")
        print(f"  Results:\n{sim_df.to_string(index=False)}")

        # Now check whether any of that is actually real: Shapiro-Wilk first,
        # then Bonferroni-corrected pairwise tests across every method pair.
        print(f"  Running significance tests...")
        _, pairwise_df, bonferroni_alpha = run_significance_tests(method_scores, ALPHA)
        slug = cat.replace(" ", "_").lower()
        pairwise_df.to_csv(f"data/graphs/{slug}_significance.csv", index=False)
        sig_pairs = pairwise_df[pairwise_df["significant"]]
        print(f"  Significant pairs (Bonferroni α={bonferroni_alpha:.4f}): "
              f"{len(sig_pairs)}/{len(pairwise_df)}")
        for _, row in sig_pairs.iterrows():
            print(f"    {row['method_1']} vs {row['method_2']}: p={row['p_value']}")

        best = sim_df.iloc[0]
        runner_up = sim_df.iloc[1] if len(sim_df) > 1 else None
        best_vs_runnerup_sig = False
        if runner_up is not None:
            match = pairwise_df[
                ((pairwise_df["method_1"] == best["method"]) & (pairwise_df["method_2"] == runner_up["method"])) |
                ((pairwise_df["method_1"] == runner_up["method"]) & (pairwise_df["method_2"] == best["method"]))
            ]
            if not match.empty:
                best_vs_runnerup_sig = bool(match.iloc[0]["significant"])

        for _, row in sim_df.iterrows():
            summary_rows.append({
                "Category":     cat,
                "Graph":        short,
                "Nodes":        stats["nodes"],
                "Edges":        stats["edges"],
                "Density_E_V2": round(density_v2, 5),
                "Avg_Degree":   stats["avg_degree"],
                "Diameter":     stats["diameter"],
                "Avg_Clustering": stats["avg_clustering"],
                "Method":       row["method"],
                "Mean_Spread":  row["mean_spread"],
                "Std_Dev":      row["std_spread"],
                "Min_Spread":   row["min_spread"],
                "Max_Spread":   row["max_spread"],
                "CI95_Lower":   row["ci95_lower"],
                "CI95_Upper":   row["ci95_upper"],
                "Pct_Infected": round(100 * row["mean_spread"] / stats["nodes"], 2),
                "Is_Best":      row["method"] == best["method"],
                "Best_vs_Runnerup_Significant": best_vs_runnerup_sig,
            })

    # ── Combined charts ─────────────────────────────────────────────────────
    print("\n" + "─"*65)
    print("  Generating combined charts...")

    draw_stats_table(all_stats_data, "data/graphs/00_graph_stats_table.png")
    draw_sir_comparison(all_results, "data/graphs/05_sir_comparison.png")
    draw_winner_heatmap(all_results, all_stats_data, "data/graphs/06_winner_heatmap.png")

    # ── Summary table ────────────────────────────────────────────────────────
    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv("data/graphs/multi_graph_results.csv", index=False)

    print("\n" + "=" * 65)
    print("FINAL SUMMARY — Best Method per Category")
    print("=" * 65)
    for cat in graphs:
        df = all_results[cat]
        best = df.iloc[0]
        n = all_stats_data[cat]["nodes"]
        pct = round(100 * best["mean_spread"] / n, 1)
        sig_rows = summary_df[(summary_df["Category"] == cat) & (summary_df["Is_Best"])]
        sig = sig_rows["Best_vs_Runnerup_Significant"].iloc[0] if len(sig_rows) else False
        marker = " [significant vs runner-up]" if sig else " [not significant vs runner-up]"
        print(f"  {cat:<18}: {best['method']:<12} → {best['mean_spread']:.0f}/{n} nodes ({pct}%){marker}")

    print("\nAll images saved to: data/graphs/")
    print("  00_graph_stats_table.png   — graph category overview table")
    print("  <category>_graph.png      — one network drawing per category")
    print("  05_sir_comparison.png      — SIR bar chart across all categories")
    print("  06_winner_heatmap.png      — heatmap of % infected per method × category")
    print("  multi_graph_results.csv    — full results table")
    print("  <category>_significance.csv — Bonferroni-corrected pairwise tests per category")


if __name__ == "__main__":
    main()
