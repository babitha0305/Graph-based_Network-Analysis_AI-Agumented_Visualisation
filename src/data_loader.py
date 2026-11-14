import networkx as nx
import pandas as pd
from pathlib import Path


BUILTIN_DATASETS = {
    "karate": nx.karate_club_graph,
    "les_miserables": nx.les_miserables_graph,
}


def load_from_csv(filepath: str) -> nx.Graph:
    path = Path(filepath)
    if not path.exists():
        raise FileNotFoundError(f"File not found: {filepath}")

    df = pd.read_csv(filepath, comment="#")

    if df.shape[1] < 2:
        raise ValueError("CSV must have at least two columns (source, target).")

    cols = list(df.columns)
    G = nx.from_pandas_edgelist(df, source=cols[0], target=cols[1])
    return G


def load_builtin(name: str) -> nx.Graph:
    name = name.lower().strip()
    if name not in BUILTIN_DATASETS:
        raise ValueError(f"Unknown dataset '{name}'. Available: {list(BUILTIN_DATASETS)}")
    return BUILTIN_DATASETS[name]()


def graph_stats(G: nx.Graph) -> dict:
    n = G.number_of_nodes()
    e = G.number_of_edges()
    degrees = [d for _, d in G.degree()]
    return {
        "nodes": n,
        "edges": e,
        "density": round(nx.density(G), 6),
        "avg_degree": round(sum(degrees) / n if n > 0 else 0, 4),
        "max_degree": max(degrees) if degrees else 0,
        "min_degree": min(degrees) if degrees else 0,
        "is_connected": nx.is_connected(G),
        "components": nx.number_connected_components(G),
        "diameter": diameter_safe(G),
        "avg_clustering": round(nx.average_clustering(G), 4),
    }


def diameter_safe(G: nx.Graph, approx_threshold: int = 500) -> int:
    """Diameter of the largest connected component. Switches to the fast
    2-sweep approximation above `approx_threshold` nodes. Exact diameter
    (BFS from every single node) just grinds to a halt on bigger graphs."""
    if G.number_of_nodes() == 0:
        return 0
    if nx.is_connected(G):
        H = G
    else:
        largest_cc = max(nx.connected_components(G), key=len)
        H = G.subgraph(largest_cc)

    if H.number_of_nodes() > approx_threshold:
        return nx.approximation.diameter(H)
    return nx.diameter(H)
