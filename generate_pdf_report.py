"""
Compile the multi-graph evaluation results and network images into a single PDF report.
Run: python generate_pdf_report.py
Output: data/graphs/multi_graph_report.pdf
"""

import datetime
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.image as mpimg
from matplotlib.backends.backend_pdf import PdfPages

BG   = "#0D1117"
PANE = "#161B22"
TEXT = "#E2E8F0"
MUTE = "#8B949E"
LINE = "#30363D"
GOLD = "#FBBF24"

OUT_DIR  = "data/graphs"
OUT_PDF  = f"{OUT_DIR}/multi_graph_report.pdf"
RESULTS_CSV = f"{OUT_DIR}/multi_graph_results.csv"

CATEGORY_ORDER = [
    "Small Sparse", "Large Sparse",
    "Small Diameter", "Large Diameter",
    "Power-Law Degree", "Regular Degree",
    "Modular", "Non-Modular",
    "High Clustering", "Low Clustering",
]


def new_page(figsize=(11.7, 8.3)):
    fig = plt.figure(figsize=figsize)
    fig.patch.set_facecolor(BG)
    return fig


def title_page(pdf, df):
    fig = new_page()
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_facecolor(BG)
    ax.axis("off")

    ax.text(0.5, 0.72, "Multi-Graph Influence Maximisation",
            ha="center", fontsize=24, fontweight="bold", color=TEXT)
    ax.text(0.5, 0.66, "SIR Diffusion Across 10 Graph Categories",
            ha="center", fontsize=15, color=MUTE)

    ax.text(0.5, 0.55,
            "Categories: size (Sparse), path length (Diameter), degree distribution,\n"
            "community structure (Modular), and clustering coefficient",
            ha="center", fontsize=11, color=TEXT, linespacing=1.8)

    n_cats = df["Category"].nunique()
    ax.text(0.5, 0.42,
            f"β=0.05   γ=0.05   runs=100   categories={n_cats}",
            ha="center", fontsize=11, color=MUTE)

    ax.text(0.5, 0.08, datetime.date.today().isoformat(),
            ha="center", fontsize=10, color=MUTE)

    pdf.savefig(fig, facecolor=BG)
    plt.close(fig)


def image_page(pdf, path, caption=None, figsize=(11.7, 8.3)):
    fig = new_page(figsize)
    ax = fig.add_axes([0.02, 0.02, 0.96, 0.92])
    ax.set_facecolor(BG)
    ax.axis("off")
    img = mpimg.imread(path)
    ax.imshow(img)
    if caption:
        fig.text(0.5, 0.965, caption, ha="center", fontsize=13,
                 fontweight="bold", color=TEXT)
    pdf.savefig(fig, facecolor=BG)
    plt.close(fig)


def two_up_page(pdf, path_a, path_b, cap_a, cap_b):
    fig = new_page()
    for i, (path, cap) in enumerate([(path_a, cap_a), (path_b, cap_b)]):
        ax = fig.add_axes([0.03 + i * 0.485, 0.03, 0.45, 0.88])
        ax.set_facecolor(BG)
        ax.axis("off")
        img = mpimg.imread(path)
        ax.imshow(img)
        ax.set_title(cap, fontsize=12, fontweight="bold", color=TEXT, pad=8)
    pdf.savefig(fig, facecolor=BG)
    plt.close(fig)


def results_table_page(pdf, df):
    fig = new_page(figsize=(11.7, 8.3))
    ax = fig.add_axes([0.02, 0.02, 0.96, 0.94])
    ax.set_facecolor(BG)
    ax.axis("off")
    fig.text(0.5, 0.97, "Full Results — Mean Spread by Method & Category",
             ha="center", fontsize=14, fontweight="bold", color=TEXT)

    cols = ["Category", "Graph", "Nodes", "Diameter", "Avg_Clustering",
            "Method", "Mean_Spread", "Std_Dev", "Pct_Infected"]
    show = df[cols].copy()
    rows = show.values.tolist()

    table = ax.table(cellText=rows, colLabels=cols, loc="center", cellLoc="center")
    table.auto_set_font_size(False)
    table.set_fontsize(7.5)
    table.scale(1, 1.35)

    for (r, c), cell in table.get_celld().items():
        cell.set_edgecolor(LINE)
        if r == 0:
            cell.set_facecolor("#1D4ED8")
            cell.set_text_props(color="white", fontweight="bold")
        else:
            is_best = bool(df.iloc[r - 1]["Is_Best"])
            cell.set_facecolor("#1E293B" if is_best else PANE)
            cell.set_text_props(color=GOLD if is_best else TEXT,
                                fontweight="bold" if is_best else "normal")

    pdf.savefig(fig, facecolor=BG)
    plt.close(fig)


def summary_page(pdf, df):
    fig = new_page(figsize=(11.7, 8.3))
    ax = fig.add_axes([0.05, 0.05, 0.9, 0.88])
    ax.set_facecolor(BG)
    ax.axis("off")
    fig.text(0.5, 0.97, "Best Method per Category",
             ha="center", fontsize=14, fontweight="bold", color=TEXT)

    best = df[df["Is_Best"]].copy()
    best = best.set_index("Category").reindex(CATEGORY_ORDER).reset_index()

    cols = ["Category", "Graph", "Diameter", "Method", "Mean_Spread", "Pct_Infected"]
    rows = best[cols].values.tolist()

    table = ax.table(cellText=rows, colLabels=cols, loc="center", cellLoc="center")
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1, 2.0)

    for (r, c), cell in table.get_celld().items():
        cell.set_edgecolor(LINE)
        if r == 0:
            cell.set_facecolor("#1D4ED8")
            cell.set_text_props(color="white", fontweight="bold")
        else:
            cell.set_facecolor(PANE)
            cell.set_text_props(color=TEXT)

    fig.text(0.5, 0.02,
             "Large Diameter is the only category where method choice changes the "
             "outcome by a wide margin (~30 nodes) — every other category saturates "
             "near 97-100% infected regardless of seed-selection method.",
             ha="center", fontsize=9, color=MUTE, wrap=True)

    pdf.savefig(fig, facecolor=BG)
    plt.close(fig)


def main():
    df = pd.read_csv(RESULTS_CSV)

    with PdfPages(OUT_PDF) as pdf:
        title_page(pdf, df)
        summary_page(pdf, df)
        image_page(pdf, f"{OUT_DIR}/00_graph_stats_table.png",
                   "Graph Category Overview")
        image_page(pdf, f"{OUT_DIR}/05_sir_comparison.png",
                   "SIR Diffusion — Mean Spread by Method & Category")
        image_page(pdf, f"{OUT_DIR}/06_winner_heatmap.png",
                   "% Network Infected — All Methods x All Categories")
        results_table_page(pdf, df)

        slug_map = {
            "Small Sparse": "small_sparse_graph.png",
            "Large Sparse": "large_sparse_graph.png",
            "Small Diameter": "small_diameter_graph.png",
            "Large Diameter": "large_diameter_graph.png",
            "Power-Law Degree": "power-law_degree_graph.png",
            "Regular Degree": "regular_degree_graph.png",
            "Modular": "modular_graph.png",
            "Non-Modular": "non-modular_graph.png",
            "High Clustering": "high_clustering_graph.png",
            "Low Clustering": "low_clustering_graph.png",
        }
        pairs = list(slug_map.items())
        for i in range(0, len(pairs), 2):
            chunk = pairs[i:i + 2]
            if len(chunk) == 2:
                (cat_a, file_a), (cat_b, file_b) = chunk
                two_up_page(pdf, f"{OUT_DIR}/{file_a}", f"{OUT_DIR}/{file_b}",
                            cat_a, cat_b)
            else:
                cat_a, file_a = chunk[0]
                image_page(pdf, f"{OUT_DIR}/{file_a}", cat_a)

    print(f"Saved: {OUT_PDF}")


if __name__ == "__main__":
    main()
