import networkx as nx
import pandas as pd


def compute_degree(G: nx.Graph) -> pd.DataFrame:
    scores = nx.degree_centrality(G)
    return _to_dataframe(scores, "degree")


def compute_betweenness(G: nx.Graph, approximate: bool = False, k: int = 500) -> pd.DataFrame:
    if approximate:
        scores = nx.betweenness_centrality(G, k=min(k, G.number_of_nodes()), normalized=True)
    else:
        scores = nx.betweenness_centrality(G, normalized=True)
    return _to_dataframe(scores, "betweenness")


def compute_closeness(G: nx.Graph) -> pd.DataFrame:
    scores = nx.closeness_centrality(G)
    return _to_dataframe(scores, "closeness")


def compute_pagerank(G: nx.Graph, alpha: float = 0.85) -> pd.DataFrame:
    scores = nx.pagerank(G, alpha=alpha)
    return _to_dataframe(scores, "pagerank")


def compute_all(G: nx.Graph, approximate_betweenness: bool = False) -> pd.DataFrame:
    degree = compute_degree(G).set_index("node")
    betweenness = compute_betweenness(G, approximate=approximate_betweenness).set_index("node")
    closeness = compute_closeness(G).set_index("node")
    pagerank = compute_pagerank(G).set_index("node")

    df = degree.join(betweenness).join(closeness).join(pagerank)
    df = df.reset_index()
    return df


def _to_dataframe(scores: dict, metric_name: str) -> pd.DataFrame:
    df = pd.DataFrame(list(scores.items()), columns=["node", metric_name])
    df = df.sort_values(metric_name, ascending=False).reset_index(drop=True)
    return df
