import random
import networkx as nx
import pandas as pd
import numpy as np


def sir_single_run(G: nx.Graph, seeds: list, beta: float, gamma: float) -> int:
    state = {node: "S" for node in G.nodes()}
    for s in seeds:
        state[s] = "I"

    while True:
        infected = [n for n, st in state.items() if st == "I"]
        susceptible = [n for n, st in state.items() if st == "S"]
        if not infected or not susceptible:
            break

        new_state = state.copy()
        for node in infected:
            if random.random() < gamma:
                new_state[node] = "R"
            else:
                for neighbour in G.neighbors(node):
                    if state[neighbour] == "S" and random.random() < beta:
                        new_state[neighbour] = "I"
        state = new_state

    return sum(1 for st in state.values() if st in ("I", "R"))


def collect_spread_scores(
    G: nx.Graph,
    seeds: list,
    beta: float,
    gamma: float,
    runs: int = 100,
) -> list:
    return [sir_single_run(G, seeds, beta, gamma) for _ in range(runs)]


def weighted_random_seeds(metrics_df: pd.DataFrame, metric: str, k: int) -> list:
    """Pick k seeds by weighted random draw instead of a hard top-k cutoff.
    This exists because of a real bug we hit: on a graph where lots of nodes
    tie on a metric (symmetric ring lattice = every node basically identical),
    plain top-k just grabs whichever k nodes happen to sort first, which
    tends to be one clustered block sitting next to each other. Weighting by
    score still favours the strongest nodes most of the time, but it doesn't
    have that failure mode, and it naturally degrades to plain random
    sampling when the metric genuinely can't tell nodes apart."""
    weights = metrics_df.set_index("node")[metric].clip(lower=0)
    total = weights.sum()
    if total <= 0:
        weights = pd.Series(1.0, index=weights.index)
        total = weights.sum()
    p = (weights / total).to_numpy()
    nodes = weights.index.to_numpy()
    return np.random.choice(nodes, size=k, replace=False, p=p).tolist()


def collect_weighted_spread_scores(
    G: nx.Graph,
    metrics_df: pd.DataFrame,
    metric: str,
    k: int,
    beta: float,
    gamma: float,
    runs: int = 100,
    n_seed_sets: int = 10,
) -> list:
    """Draw n_seed_sets different weighted-random seed sets for `metric` and
    run SIR from each, instead of just trusting one fixed top-k pick. Gives a
    much more honest read on how good a metric's ranking actually is, not
    just how lucky (or artifact-prone) one particular seed set was."""
    runs_per_set = max(1, runs // n_seed_sets)
    scores = []
    for _ in range(n_seed_sets):
        seeds = weighted_random_seeds(metrics_df, metric, k)
        scores.extend(collect_spread_scores(G, seeds, beta, gamma, runs_per_set))
    return scores


def evaluate_metric(
    G: nx.Graph,
    metrics_df: pd.DataFrame,
    metric: str,
    k: int = 10,
    beta: float = 0.1,
    gamma: float = 0.05,
    runs: int = 100,
) -> dict:
    top_nodes = metrics_df.nlargest(k, metric)["node"].tolist()
    spread_scores = [
        sir_single_run(G, top_nodes, beta, gamma) for _ in range(runs)
    ]
    return {
        "metric": metric,
        "seeds": top_nodes,
        "mean_spread": round(float(np.mean(spread_scores)), 2),
        "std_spread": round(float(np.std(spread_scores)), 2),
        "runs": runs,
    }


def compare_all_metrics(
    G: nx.Graph,
    metrics_df: pd.DataFrame,
    k: int = 10,
    beta: float = 0.1,
    gamma: float = 0.05,
    runs: int = 100,
    node2vec_seeds: list = None,
) -> pd.DataFrame:
    classical = ["degree", "betweenness", "closeness", "pagerank"]
    results = []

    for metric in classical:
        if metric in metrics_df.columns:
            res = evaluate_metric(G, metrics_df, metric, k, beta, gamma, runs)
            results.append({
                "method": metric.capitalize(),
                "mean_spread": res["mean_spread"],
                "std_spread": res["std_spread"],
            })

    if node2vec_seeds:
        seeds = node2vec_seeds[:k]
        spread_scores = [sir_single_run(G, seeds, beta, gamma) for _ in range(runs)]
        results.append({
            "method": "Node2Vec",
            "mean_spread": round(float(np.mean(spread_scores)), 2),
            "std_spread": round(float(np.std(spread_scores)), 2),
        })

    df = pd.DataFrame(results).sort_values("mean_spread", ascending=False).reset_index(drop=True)
    df.index += 1
    return df
