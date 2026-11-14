import networkx as nx
import numpy as np
import pandas as pd
from node2vec import Node2Vec
import plotly.express as px


def train_node2vec(
    G: nx.Graph,
    dimensions: int = 128,
    walk_length: int = 30,
    num_walks: int = 200,
    p: float = 1.0,
    q: float = 1.0,
    workers: int = 1,
) -> dict:
    n2v = Node2Vec(
        G,
        dimensions=dimensions,
        walk_length=walk_length,
        num_walks=num_walks,
        p=p,
        q=q,
        workers=workers,
        quiet=True,
    )
    model = n2v.fit(window=10, min_count=1, batch_words=4)
    embeddings = {int(node): model.wv[str(node)] for node in G.nodes()}
    return embeddings


def top_nodes_by_embedding(
    embeddings: dict,
    k: int = 10,
) -> list:
    """Rank by embedding-vector L2 norm. Only kept around for comparison.
    Turns out this picks under-trained peripheral nodes on Facebook and loses
    badly to every other seed-selection method (t-test, p<0.0001 vs all six
    alternatives, see data/graphs/facebook_significance.csv). Use
    top_nodes_by_centroid instead."""
    norms = {node: float(np.linalg.norm(vec)) for node, vec in embeddings.items()}
    sorted_nodes = sorted(norms, key=norms.get, reverse=True)
    return sorted_nodes[:k]


def top_nodes_by_centroid(
    embeddings: dict,
    k: int = 10,
) -> list:
    """Rank by proximity to the mean embedding, the most structurally
    central nodes in the embedding space. Reaches 96.1% of the network on
    Facebook (vs 69.1% for the norm heuristic) and holds up statistically
    against Degree/Betweenness/Closeness/K-Core/Hybrid (all p>0.28). This is
    the one to use."""
    nodes = list(embeddings.keys())
    matrix = np.array([embeddings[n] for n in nodes])
    centroid = matrix.mean(axis=0)
    dists = {node: float(np.linalg.norm(embeddings[node] - centroid)) for node in nodes}
    return sorted(dists, key=dists.get)[:k]


def umap_projection(embeddings: dict) -> pd.DataFrame:
    try:
        import umap
    except ImportError:
        raise ImportError("umap-learn is required: pip install umap-learn")

    nodes = list(embeddings.keys())
    matrix = np.array([embeddings[n] for n in nodes])

    reducer = umap.UMAP(n_components=2, random_state=42)
    coords = reducer.fit_transform(matrix)

    return pd.DataFrame({
        "node": nodes,
        "x": coords[:, 0],
        "y": coords[:, 1],
    })


def umap_scatter(umap_df: pd.DataFrame, top_nodes: list = None) -> object:
    df = umap_df.copy()
    df["highlight"] = df["node"].apply(
        lambda n: "Top node" if top_nodes and n in top_nodes else "Other"
    )
    fig = px.scatter(
        df,
        x="x",
        y="y",
        color="highlight",
        hover_data=["node"],
        color_discrete_map={"Top node": "#ff7f0e", "Other": "#1f77b4"},
        title="Node2Vec Embeddings — UMAP Projection",
        labels={"x": "UMAP-1", "y": "UMAP-2"},
    )
    fig.update_traces(marker=dict(size=5, opacity=0.7))
    fig.update_layout(
        plot_bgcolor="#0e1117",
        paper_bgcolor="#0e1117",
        font_color="white",
    )
    return fig
