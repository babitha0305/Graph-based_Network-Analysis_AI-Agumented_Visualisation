import pytest
import networkx as nx
from src.data_loader import load_builtin, graph_stats


def test_karate_loads():
    G = load_builtin("karate")
    assert G.number_of_nodes() == 34
    assert G.number_of_edges() == 78


def test_graph_stats_keys():
    G = load_builtin("karate")
    stats = graph_stats(G)
    for key in ("nodes", "edges", "density", "avg_degree", "is_connected"):
        assert key in stats


def test_unknown_dataset_raises():
    with pytest.raises(ValueError):
        load_builtin("nonexistent")
