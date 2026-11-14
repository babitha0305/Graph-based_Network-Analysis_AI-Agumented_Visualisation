import networkx as nx
from src.simulation import sir_single_run, evaluate_metric, compare_all_metrics
from src.metrics import compute_all


def test_sir_returns_integer():
    G = nx.karate_club_graph()
    result = sir_single_run(G, seeds=[0], beta=0.3, gamma=0.1)
    assert isinstance(result, int)
    assert 0 <= result <= G.number_of_nodes()


def test_sir_zero_beta_no_spread():
    G = nx.karate_club_graph()
    result = sir_single_run(G, seeds=[0], beta=0.0, gamma=1.0)
    assert result == 1


def test_sir_full_spread():
    G = nx.complete_graph(10)
    result = sir_single_run(G, seeds=[0], beta=1.0, gamma=0.0)
    assert result == 10


def test_evaluate_metric_structure():
    G = nx.karate_club_graph()
    df = compute_all(G)
    result = evaluate_metric(G, df, "degree", k=3, beta=0.2, gamma=0.1, runs=10)
    assert "mean_spread" in result
    assert "std_spread" in result
    assert len(result["seeds"]) == 3


def test_compare_all_metrics_returns_dataframe():
    G = nx.karate_club_graph()
    df = compute_all(G)
    results = compare_all_metrics(G, df, k=3, beta=0.2, gamma=0.1, runs=10)
    assert len(results) == 4
    assert "method" in results.columns
    assert "mean_spread" in results.columns
