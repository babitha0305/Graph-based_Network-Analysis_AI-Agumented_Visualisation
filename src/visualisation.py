import networkx as nx
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from pyvis.network import Network
from scipy.stats import spearmanr, kendalltau


METRIC_COLOURS = {
    "degree":      "#1f77b4",
    "betweenness": "#ff7f0e",
    "closeness":   "#2ca02c",
    "pagerank":    "#d62728",
}

COMMUNITY_PALETTE = [
    "#60A5FA", "#34D399", "#F59E0B", "#F87171",
    "#A78BFA", "#FB7185", "#2DD4BF", "#FBBF24",
    "#818CF8", "#4ADE80", "#F472B6", "#38BDF8",
    "#E879F9", "#A3E635", "#FB923C", "#94A3B8",
]


def detect_communities(G: nx.Graph) -> dict:
    """Returns {node: community_id} using Louvain algorithm."""
    try:
        from networkx.algorithms.community import louvain_communities
        communities = louvain_communities(G, seed=42)
    except Exception:
        from networkx.algorithms.community import greedy_modularity_communities
        communities = list(greedy_modularity_communities(G))
    node_community = {}
    for i, comm in enumerate(communities):
        for node in comm:
            node_community[node] = i
    return node_community, len(communities)


def _blend_hex(colour_a: str, colour_b: str, t: float) -> str:
    """Linear-interpolate between two #rrggbb colours at t in [0, 1]."""
    a = tuple(int(colour_a[i:i + 2], 16) for i in (1, 3, 5))
    b = tuple(int(colour_b[i:i + 2], 16) for i in (1, 3, 5))
    rgb = tuple(round(a[i] + (b[i] - a[i]) * t) for i in range(3))
    return f"#{rgb[0]:02x}{rgb[1]:02x}{rgb[2]:02x}"


def build_pyvis_network(
    G: nx.Graph,
    metrics_df: pd.DataFrame,
    metric: str = "degree",
    height: str = "600px",
    width: str = "100%",
    show_communities: bool = False,
) -> Network:
    net = Network(height=height, width=width, bgcolor="#0e1117", font_color="white")
    net.barnes_hut(gravity=-8000, central_gravity=0.3, spring_length=100)

    scores = metrics_df.set_index("node")[metric]
    min_s, max_s = scores.min(), scores.max()
    score_range = max_s - min_s if max_s != min_s else 1

    all_metrics = ["degree", "betweenness", "closeness", "pagerank"]

    # Detect communities if overlay is enabled
    node_community = {}
    if show_communities:
        node_community, _ = detect_communities(G)

    for node in G.nodes():
        score = scores.get(node, 0)
        size = 10 + 30 * (score - min_s) / score_range

        if show_communities and node in node_community:
            comm_id = node_community[node]
            colour = COMMUNITY_PALETTE[comm_id % len(COMMUNITY_PALETTE)]
        else:
            colour = _blend_hex("#30363D", METRIC_COLOURS.get(metric, "#1f77b4"),
                                 (score - min_s) / score_range)

        row = metrics_df[metrics_df["node"] == node]
        tooltip_parts = [f"<b>Node {node}</b>"]
        if show_communities and node in node_community:
            tooltip_parts.append(f"Community: {node_community[node]}")
        for m in all_metrics:
            if m in metrics_df.columns:
                val = row[m].values[0] if len(row) else 0
                tooltip_parts.append(f"{m}: {val:.4f}")
        tooltip = "<br>".join(tooltip_parts)

        net.add_node(node, size=size, color=colour, title=tooltip, label=str(node))

    for u, v in G.edges():
        net.add_edge(u, v, color="#555555")

    return net


def pyvis_to_html(net: Network) -> str:
    import tempfile, os
    with tempfile.NamedTemporaryFile(suffix=".html", delete=False, mode="w") as f:
        path = f.name
    try:
        net.save_graph(path)
        with open(path, "r", encoding="utf-8") as f:
            return f.read()
    finally:
        os.unlink(path)


def bar_chart(metrics_df: pd.DataFrame, metric: str, top_n: int = 10) -> go.Figure:
    df = metrics_df.nlargest(top_n, metric)[["node", metric]].copy()
    df["node"] = df["node"].astype(str)
    colour = METRIC_COLOURS.get(metric, "#1f77b4")
    fig = px.bar(
        df,
        x="node",
        y=metric,
        title=f"Top {top_n} nodes by {metric.capitalize()} Centrality",
        labels={"node": "Node", metric: metric.capitalize()},
        color_discrete_sequence=[colour],
    )
    fig.update_layout(plot_bgcolor="#0e1117", paper_bgcolor="#0e1117", font_color="white")
    return fig


def correlation_heatmap(metrics_df: pd.DataFrame, method: str = "spearman") -> go.Figure:
    cols = ["degree", "betweenness", "closeness", "pagerank"]
    cols = [c for c in cols if c in metrics_df.columns]
    n = len(cols)
    matrix = [[0.0] * n for _ in range(n)]

    for i, c1 in enumerate(cols):
        for j, c2 in enumerate(cols):
            if method == "spearman":
                r, _ = spearmanr(metrics_df[c1], metrics_df[c2])
            else:
                r, _ = kendalltau(metrics_df[c1], metrics_df[c2])
            matrix[i][j] = round(r, 4)

    fig = go.Figure(go.Heatmap(
        z=matrix,
        x=cols,
        y=cols,
        colorscale="RdBu",
        zmin=-1, zmax=1,
        text=[[f"{v:.2f}" for v in row] for row in matrix],
        texttemplate="%{text}",
    ))
    fig.update_layout(
        title=f"{method.capitalize()} Correlation Heatmap",
        plot_bgcolor="#0e1117",
        paper_bgcolor="#0e1117",
        font_color="white",
    )
    return fig
