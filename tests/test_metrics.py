import pytest
import networkx as nx
from src.metrics import compute_degree, compute_betweenness, compute_closeness, compute_pagerank, compute_all


# --- Star graph invariants ---

def test_star_hub_degree_is_one():
    G = nx.star_graph(10)
    df = compute_degree(G)
    assert df.iloc[0]["degree"] == pytest.approx(1.0)


def test_star_hub_betweenness_is_one():
    G = nx.star_graph(10)
    df = compute_betweenness(G)
    assert df.iloc[0]["betweenness"] == pytest.approx(1.0)


# --- Complete graph invariants ---

def test_complete_graph_equal_closeness():
    G = nx.complete_graph(6)
    df = compute_closeness(G)
    scores = df["closeness"].tolist()
    assert max(scores) - min(scores) < 1e-9


# --- Path graph invariants ---

def test_path_graph_central_node_highest_betweenness():
    G = nx.path_graph(9)  # nodes 0-8, centre is node 4
    df = compute_betweenness(G)
    top_node = df.iloc[0]["node"]
    assert top_node == 4


# --- Karate Club benchmark ---

def test_karate_top_nodes():
    G = nx.karate_club_graph()
    df = compute_all(G)
    # Nodes 0 and 33 must appear in top 3 for degree
    top3_degree = df.nlargest(3, "degree")["node"].tolist()
    assert 0 in top3_degree
    assert 33 in top3_degree


def test_compute_all_columns():
    G = nx.karate_club_graph()
    df = compute_all(G)
    for col in ("node", "degree", "betweenness", "closeness", "pagerank"):
        assert col in df.columns
    assert len(df) == 34
