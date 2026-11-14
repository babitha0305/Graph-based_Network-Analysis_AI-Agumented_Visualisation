import os
import tempfile

import streamlit as st
import networkx as nx
import pandas as pd

from src.data_loader import load_from_csv, load_builtin, graph_stats
from src.metrics import compute_all
from src.visualisation import build_pyvis_network, pyvis_to_html, bar_chart, correlation_heatmap, detect_communities
from src.simulation import compare_all_metrics
from src.embeddings import (
    train_node2vec, top_nodes_by_embedding, top_nodes_by_centroid,
    umap_projection, umap_scatter,
)
from src.llm_interpreter import get_llm_explanation, fallback_explanation

def _default_api_key() -> str:
    """Grab the Anthropic key from env/secrets. Never hardcode it here.
    Empty string means "nothing configured", which just falls back to the
    masked sidebar input."""
    key = os.environ.get("ANTHROPIC_API_KEY", "")
    if key:
        return key
    try:
        return st.secrets.get("ANTHROPIC_API_KEY", "")
    except Exception:
        return ""


st.set_page_config(page_title="Social Network Analyser", layout="wide", page_icon="🔗")
st.title("Graph-Based Social Network Analysis")
st.caption("Degree · Betweenness · Closeness · PageRank · Node2Vec  |  SIR Diffusion · LLM Interpretation")

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.header("Dataset")
    source = st.radio("Source", ["Built-in dataset", "Upload CSV"])

    if source == "Built-in dataset":
        dataset = st.selectbox("Dataset", ["karate", "les_miserables"])
        if st.button("Load dataset"):
            G = load_builtin(dataset)
            st.session_state["G"] = G
            st.session_state["metrics_df"] = compute_all(G)
            st.session_state.pop("sim_results", None)
            st.session_state.pop("embeddings", None)
            st.success(f"Loaded {dataset}")
    else:
        uploaded = st.file_uploader("Edge-list CSV (source, target)", type="csv")
        if uploaded and st.button("Load CSV"):
            with tempfile.NamedTemporaryFile(delete=False, suffix=".csv") as f:
                f.write(uploaded.read())
                tmp_path = f.name
            try:
                G = load_from_csv(tmp_path)
                approx = G.number_of_nodes() > 1000
                st.session_state["G"] = G
                st.session_state["metrics_df"] = compute_all(G, approximate_betweenness=approx)
                st.session_state.pop("sim_results", None)
                st.session_state.pop("embeddings", None)
                st.success(f"Loaded: {G.number_of_nodes()} nodes, {G.number_of_edges()} edges")
            except Exception as e:
                st.error(str(e))
            finally:
                os.unlink(tmp_path)

    st.divider()
    st.header("Display")
    metric = st.selectbox("Metric", ["degree", "betweenness", "closeness", "pagerank"])
    top_n = st.slider("Top-N nodes", 5, 30, 10)
    corr_method = st.selectbox("Correlation method", ["spearman", "kendall"])
    show_communities = st.toggle("Louvain community overlay", value=False)

    st.divider()
    st.header("SIR Simulation")
    beta = st.slider("β — infection rate", 0.01, 0.5, 0.1, 0.01)
    gamma = st.slider("γ — recovery rate", 0.01, 0.5, 0.05, 0.01)
    seed_k = st.slider("Seed set size (k)", 1, 20, 10)
    sim_runs = st.selectbox("Monte Carlo runs", [50, 100, 200, 500], index=1)
    run_sim = st.button("Run SIR Simulation")

    st.divider()
    st.header("Node2Vec")
    n2v_walks = st.slider("Num walks", 50, 300, 100, 50)
    n2v_length = st.slider("Walk length", 10, 80, 30, 10)
    n2v_seed_method = st.selectbox(
        "Seed-selection heuristic",
        ["Centroid (recommended)", "Norm (legacy)"],
        help="Centroid is statistically on par with classical centrality methods "
             "on Facebook (p>0.28); Norm significantly underperforms (p<0.0001).",
    )
    run_n2v = st.button("Train Node2Vec")

    st.divider()
    st.header("LLM Interpretation")
    api_key = _default_api_key()
    if api_key:
        st.caption("Anthropic API key loaded from environment/secrets.")
    else:
        api_key = st.text_input(
            "Anthropic API key (optional — set ANTHROPIC_API_KEY instead to avoid entering it here)",
            type="password",
        )
    run_llm = st.button("Generate Explanation")

# ── Guard ─────────────────────────────────────────────────────────────────────
if "G" not in st.session_state:
    st.info("Load a dataset from the sidebar to begin.")
    st.stop()

G = st.session_state["G"]
metrics_df = st.session_state["metrics_df"]
stats = graph_stats(G)

# ── Stats bar ─────────────────────────────────────────────────────────────────
_, n_comms = detect_communities(G)
c1, c2, c3, c4, c5, c6 = st.columns(6)
c1.metric("Nodes", stats["nodes"])
c2.metric("Edges", stats["edges"])
c3.metric("Density", stats["density"])
c4.metric("Avg Degree", stats["avg_degree"])
c5.metric("Connected", "Yes" if stats["is_connected"] else f"No ({stats['components']})")
c6.metric("Communities", n_comms)

st.divider()

# ── Network + ranked table ────────────────────────────────────────────────────
left, right = st.columns([3, 2])

with left:
    if show_communities:
        st.subheader("Network — coloured by Louvain Community")
    else:
        st.subheader(f"Network — coloured by {metric.capitalize()}")
    net = build_pyvis_network(G, metrics_df, metric=metric, show_communities=show_communities)
    html = pyvis_to_html(net)
    st.components.v1.html(html, height=620, scrolling=False)

with right:
    st.subheader(f"Top {top_n} nodes — {metric.capitalize()}")
    display_df = metrics_df.nlargest(top_n, metric)[["node", metric]].reset_index(drop=True)
    display_df.index += 1
    st.dataframe(display_df, use_container_width=True)
    st.plotly_chart(bar_chart(metrics_df, metric, top_n), use_container_width=True)

st.divider()

# ── Correlation heatmap ───────────────────────────────────────────────────────
st.subheader("Cross-Metric Correlation")
st.plotly_chart(correlation_heatmap(metrics_df, method=corr_method), use_container_width=True)

st.divider()

# ── SIR Simulation ────────────────────────────────────────────────────────────
st.subheader("SIR Diffusion Simulation")

if run_sim:
    with st.spinner(f"Running {sim_runs} Monte Carlo SIR simulations…"):
        n2v_seeds = st.session_state.get("n2v_top_nodes", None)
        sim_results = compare_all_metrics(
            G, metrics_df,
            k=seed_k, beta=beta, gamma=gamma,
            runs=sim_runs,
            node2vec_seeds=n2v_seeds,
        )
        st.session_state["sim_results"] = sim_results

if "sim_results" in st.session_state:
    sim_results = st.session_state["sim_results"]
    st.dataframe(sim_results, use_container_width=True)

    import plotly.express as px
    fig = px.bar(
        sim_results,
        x="method", y="mean_spread",
        error_y="std_spread",
        title=f"Mean Infected Nodes per Method (k={seed_k}, β={beta}, γ={gamma})",
        labels={"method": "Method", "mean_spread": "Mean Spread"},
        color="method",
    )
    fig.update_layout(plot_bgcolor="#0e1117", paper_bgcolor="#0e1117", font_color="white")
    st.plotly_chart(fig, use_container_width=True)
else:
    st.info("Configure SIR parameters in the sidebar and click **Run SIR Simulation**.")

st.divider()

# ── Node2Vec ──────────────────────────────────────────────────────────────────
st.subheader("Node2Vec Embeddings — UMAP Projection")

if run_n2v:
    with st.spinner("Training Node2Vec… this may take a minute on large graphs."):
        try:
            embeddings = train_node2vec(G, num_walks=n2v_walks, walk_length=n2v_length)
            st.session_state["embeddings"] = embeddings
            seed_fn = (top_nodes_by_centroid if n2v_seed_method.startswith("Centroid")
                       else top_nodes_by_embedding)
            st.session_state["n2v_top_nodes"] = seed_fn(embeddings, k=seed_k)
            st.success("Node2Vec training complete.")
        except Exception as e:
            st.error(f"Node2Vec failed: {e}")

if "embeddings" in st.session_state:
    with st.spinner("Computing UMAP projection…"):
        umap_df = umap_projection(st.session_state["embeddings"])
        top_nodes = st.session_state.get("n2v_top_nodes", [])
        st.plotly_chart(umap_scatter(umap_df, top_nodes), use_container_width=True)
        st.caption(f"Top {seed_k} nodes by {n2v_seed_method} (highlighted): {top_nodes}")
else:
    st.info("Click **Train Node2Vec** in the sidebar to compute embeddings.")

st.divider()

# ── LLM Interpretation ────────────────────────────────────────────────────────
st.subheader("AI Interpretation")

if run_llm:
    sim_results = st.session_state.get("sim_results", pd.DataFrame())
    if api_key:
        with st.spinner("Calling Anthropic API…"):
            try:
                explanation = get_llm_explanation(
                    metrics_df, sim_results, stats, api_key=api_key, top_n=top_n
                )
                st.session_state["llm_text"] = explanation
            except Exception as e:
                st.error(f"API error: {e}")
                st.session_state["llm_text"] = fallback_explanation(metrics_df, sim_results, stats, top_n)
    else:
        st.session_state["llm_text"] = fallback_explanation(metrics_df, sim_results, stats, top_n)

if "llm_text" in st.session_state:
    st.info(st.session_state["llm_text"])
else:
    st.info("Click **Generate Explanation** in the sidebar (API key optional — fallback text works without one).")

st.divider()

# ── Export ────────────────────────────────────────────────────────────────────
st.subheader("Export")
col1, col2 = st.columns(2)
with col1:
    csv_metrics = metrics_df.to_csv(index=False)
    st.download_button("Download metrics (CSV)", csv_metrics, "metrics.csv", "text/csv")
with col2:
    if "sim_results" in st.session_state:
        csv_sim = st.session_state["sim_results"].to_csv(index=False)
        st.download_button("Download SIR results (CSV)", csv_sim, "sir_results.csv", "text/csv")
