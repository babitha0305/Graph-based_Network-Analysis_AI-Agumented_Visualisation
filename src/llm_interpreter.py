import anthropic
import pandas as pd


def build_prompt(
    metrics_df: pd.DataFrame,
    sim_results: pd.DataFrame,
    graph_stats: dict,
    top_n: int = 5,
) -> str:
    top_nodes = metrics_df.nlargest(top_n, "degree")[
        ["node", "degree", "betweenness", "closeness", "pagerank"]
    ].to_string(index=False)

    sim_table = sim_results[["method", "mean_spread", "std_spread"]].to_string(index=False)

    prompt = f"""You are a social network analysis expert. Explain the following results in clear,
plain English suitable for a non-specialist reader. Be concise (3-5 sentences per section).

## Network Overview
- Nodes: {graph_stats['nodes']}
- Edges: {graph_stats['edges']}
- Density: {graph_stats['density']}
- Average degree: {graph_stats['avg_degree']}
- Connected: {graph_stats['is_connected']}

## Top {top_n} Most Influential Nodes (by all metrics)
{top_nodes}

## SIR Diffusion Simulation Results (mean infected nodes out of {graph_stats['nodes']})
{sim_table}

Please provide:
1. A brief interpretation of the network structure.
2. Which nodes appear most influential and why.
3. Which method best identified influential spreaders based on the SIR results, and what this means.
"""
    return prompt


def get_llm_explanation(
    metrics_df: pd.DataFrame,
    sim_results: pd.DataFrame,
    graph_stats: dict,
    api_key: str,
    top_n: int = 5,
    model: str = "claude-haiku-4-5-20251001",
) -> str:
    prompt = build_prompt(metrics_df, sim_results, graph_stats, top_n)

    client = anthropic.Anthropic(api_key=api_key)
    message = client.messages.create(
        model=model,
        max_tokens=1024,
        messages=[{"role": "user", "content": prompt}],
    )
    return message.content[0].text


def fallback_explanation(
    metrics_df: pd.DataFrame,
    sim_results: pd.DataFrame,
    graph_stats: dict,
    top_n: int = 5,
) -> str:
    top = metrics_df.nlargest(top_n, "degree")["node"].tolist()
    best_method = sim_results.iloc[0]["method"] if len(sim_results) > 0 else "Unknown"
    best_spread = sim_results.iloc[0]["mean_spread"] if len(sim_results) > 0 else 0

    return (
        f"This network contains {graph_stats['nodes']} nodes and {graph_stats['edges']} edges "
        f"with an average degree of {graph_stats['avg_degree']}. "
        f"The most influential nodes by degree centrality are: {top}. "
        f"The SIR diffusion simulation found that {best_method} best identifies influential spreaders, "
        f"with an average spread of {best_spread} nodes infected."
    )
