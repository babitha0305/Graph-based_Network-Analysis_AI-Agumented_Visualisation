# Graph-Based Social Network Analysis with AI-Augmented Visualisation

**University of Liverpool, COMP702 MSc Project**
**Student:** Babitha Rani Marupally
**Supervisor:** Konstantinos Tsakalidis

---

## Project Overview

An interactive browser-based platform for Social Network Analysis. It computes the classical centrality metrics, runs SIR diffusion simulations to actually test them, trains Node2Vec embeddings, and uses an LLM to explain the results in plain language.

**Research Question:** Which method best identifies influential nodes in a social network when evaluated using diffusion-based influence spreading?

---

## Features

- **Four centrality metrics:** Degree, Betweenness, Closeness, PageRank
- **Interactive Pyvis network graph** with node size and colour encoding metric score
- **Louvain community detection overlay** on network visualisation
- **SIR diffusion simulation** with configurable β, γ, and seed set size k (100 Monte Carlo runs)
- **Node2Vec embeddings** with UMAP 2D scatter plot visualisation
- **Novel seed selection methods:** K-Core, Community-Aware, Hybrid Composite, N2V-Centroid
- **Statistical significance testing:** Shapiro-Wilk + pairwise t-test/Mann-Whitney U with Bonferroni correction, run identically across the Facebook network and all 10 multi-graph categories (`src/significance.py`)
- **LLM interpretation** via Anthropic API (key loaded from `ANTHROPIC_API_KEY` env var / Streamlit secrets first, with a rule-based fallback and a masked manual-entry option for local dev)
- **Spearman and Kendall-τ** cross-metric correlation heatmaps
- **CSV export** of all metric results and simulation outputs
- **Multi-graph evaluation** across 10 categories spanning size, diameter, degree distribution, community structure, and clustering coefficient

---

## Datasets

| Dataset | Nodes | Edges | Role |
|---------|-------|-------|------|
| Zachary's Karate Club | 34 | 78 | Implementation validation |
| Stanford SNAP Facebook Ego-Network | 4,039 | 88,234 | Primary research dataset |

Edge count checked against the published SNAP figure and it matches exactly. An earlier version of the CSV conversion was quietly dropping one edge (88,233 loaded instead of 88,234) because the missing header row got read as data. Fixed via `prepare_facebook_data.py`, see Setup below.

---

## Project Structure

```
Msc_project/
├── app.py                        # Streamlit dashboard (main entry point)
├── analyse.py                    # Phase 7 full analysis on Facebook network
├── improved_analysis.py          # Novel methods + statistical significance testing
├── multi_graph_analysis.py       # 10-category graph evaluation, with significance testing per category
├── statistical_tests.py          # Bonferroni-corrected pairwise significance tests (Facebook, β=0.1)
├── facebook_beta005_tests.py     # Same tests for the classical metrics at β=0.05 (Key Results)
├── prepare_facebook_data.py      # Reproducible SNAP facebook_combined.txt -> facebook.csv conversion
├── generate_pdf_report.py        # Compiles multi-graph results + charts into a PDF report
├── requirements.txt              # All dependencies
├── src/
│   ├── data_loader.py            # CSV + NetworkX dataset loading + graph stats (incl. diameter, clustering)
│   ├── metrics.py                # Degree, Betweenness, Closeness, PageRank
│   ├── visualisation.py          # Pyvis network, Plotly charts, heatmaps
│   ├── simulation.py             # SIR diffusion simulation engine
│   ├── embeddings.py             # Node2Vec training + UMAP projection (norm and centroid seed heuristics)
│   ├── significance.py           # Shared Shapiro-Wilk + Bonferroni-corrected significance testing
│   └── llm_interpreter.py        # Anthropic API + fallback explanation
├── tests/
│   ├── test_data_loader.py       # 3 unit tests
│   ├── test_metrics.py           # 6 unit tests
│   └── test_simulation.py        # 5 unit tests
└── data/
    ├── facebook_combined.txt     # Raw SNAP edge list (source)
    ├── facebook.csv              # Converted Stanford SNAP Facebook edge list, with header
    ├── facebook_metrics.csv      # Pre-computed centrality metrics
    ├── facebook_sir_results.csv  # SIR simulation results (β=0.1)
    ├── facebook_beta005_*.csv    # β=0.05 summary, significance tests and raw scores
    └── graphs/                   # Generated graph visualisations, per-category CSVs and significance tests
```

---

## Setup

### 1. Clone the repository
```bash
git clone <repository-url>
cd Msc_project
```

### 2. Create virtual environment
```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
```

### 3. Install dependencies
```powershell
pip install -r requirements.txt
```

### 4. Add the Facebook dataset
Download `facebook_combined.txt` from [Stanford SNAP](https://snap.stanford.edu/data/ego-Facebook.html) into `data/`, then convert it with the reproducible script. Do **not** convert manually: a naive space-to-comma replace omits the header row, which causes the first edge to be silently read as a column header and dropped.
```powershell
python prepare_facebook_data.py
```
This writes `data/facebook.csv` with a proper header, verified to load as exactly 4,039 nodes / 88,234 edges.

### 5. (Optional) Configure the Anthropic API key
For the LLM interpretation panel, set the key as an environment variable rather than typing it into the dashboard:
```powershell
$env:ANTHROPIC_API_KEY = "sk-ant-..."
```
Or add it to `.streamlit/secrets.toml` as `ANTHROPIC_API_KEY = "sk-ant-..."`. If neither is set, the dashboard falls back to a masked manual-entry field, and to a fully deterministic rule-based explanation if no key is supplied at all.

---

## Running the Dashboard

```powershell
streamlit run app.py
```

Opens automatically in the browser at `http://localhost:8501`.

**Usage:**
1. Select a dataset from the sidebar (Karate Club or upload Facebook CSV)
2. Switch between metrics to update the network graph
3. Toggle **Louvain community overlay** to colour nodes by community
4. Configure SIR parameters and click **Run SIR Simulation**
5. Click **Train Node2Vec** to compute embeddings and UMAP projection
6. Click **Generate Explanation** for AI interpretation (API key optional)

---

## Running the Analysis Scripts

```powershell
# One-time: convert the raw SNAP dataset (see Setup step 4)
python prepare_facebook_data.py

# Full Facebook network analysis (Phase 7)
python analyse.py

# Novel methods + statistical significance testing
python improved_analysis.py

# Multi-graph evaluation: 10 categories, with Bonferroni significance
# testing per category, saved to data/graphs/<category>_significance.csv
python multi_graph_analysis.py

# Bonferroni significance tests only (Facebook, β=0.1)
python statistical_tests.py

# Key Results: classical metrics on Facebook at β=0.05, fixed random seed
python facebook_beta005_tests.py

# Compile the multi-graph results + charts into a PDF report
python generate_pdf_report.py
```

---

## Running Tests

```powershell
pytest tests/ -v
```

14 tests total, all passing.

---

## Key Results

### Facebook Ego-Network (β=0.05, k=10, 100 runs): the recommended metric, proven on real data

| Rank | Method | Mean Spread | % Infected | PageRank vs. this method |
|------|--------|-------------|------------|--------------------------|
| 1 | **PageRank** | 3,923.54 | 97.14% | n/a |
| 2= | Degree | 3,895.84 | 96.46% | p = 0.0031 |
| 2= | Betweenness | 3,895.84 | 96.46% | p = 0.0001 |
| 4 | Closeness | 3,871.50 | 95.85% | p = 0.0003 |

All three PageRank comparisons are significant after Bonferroni correction (α = 0.05/6 = 0.0083). No other pair is. Produced by `facebook_beta005_tests.py` (random seed 42) and saved in `data/facebook_beta005_*.csv`.

This is a fixed-seed rerun, so the means differ slightly from the original run, whose raw scores were not saved (PageRank 3,932.14, Degree 3,894.31, Betweenness 3,888.45, Closeness 3,870.33). The conclusion is the same.

**Why the β=0.1 files look different.** `data/facebook_sir_summary.csv` and `data/facebook_significance_tests.csv` come from `statistical_tests.py`, which uses β=0.1. PageRank still has the highest mean there (98.66%), but the classical methods all infect about 98% of the network and no pair is significant after correction (α = 0.005, 10 pairs including Node2Vec). At higher transmission rates the network is close to saturation, which leaves little room to tell the methods apart.

Under standard top-k seed selection, the approach any real deployment would actually use, PageRank beats all three classical alternatives on the real network, and it's not close to chance. That's the headline finding here, with one caveat worth reading: see *Robustness check* below.

### Multi-graph generalisability study (10 categories, same significance testing)
- Eight of the ten categories, Small Sparse, Small Diameter, Power-Law Degree, Regular Degree, Modular, Non-Modular, High Clustering, and Low Clustering, come back with zero significant pairwise differences between the four classical methods. Once a network is saturated enough, it just doesn't matter which metric you picked: everyone lands somewhere between 82% and 99.5% infected.
- **Large Diameter** (ring-lattice, diameter 38) is the one exception, and only partially at that. Betweenness has the highest mean (190.41, 63.5%) and clears significance against the weakest method, PageRank (p=0.0018), but not against its actual runner-up, Degree (p=0.078). Real effect, just not quite the clean "Betweenness wins long-diameter graphs" story it might look like at first glance. See below.

### Robustness check: seed-selection sensitivity (disclosed limitation)
We didn't want to trust the top-k results above just because they came from one fixed, deterministic seed set per metric, so two follow-up experiments were run across all 10 categories: a random-seed baseline, and a version that draws 10 different seed sets per metric (weighted by that metric's own score) instead of always taking the exact same top-10.
- Large Diameter, it turns out, was a tie-breaking artifact. A p=0 Watts-Strogatz ring lattice is vertex-transitive, meaning every node scores almost identically on every metric, so deterministic top-k wasn't picking anything meaningful. It was just grabbing whichever k nodes happened to sort first, which turned out to be one clustered block of neighbours. Switch to weighted-random seed selection and all methods land within ~10 nodes of each other, nothing significant (0/10 pairs). Worth knowing before you trust centrality rankings on a highly symmetric graph.
- On Facebook, though, **PageRank's edge is more fragile than it first looked.** Swap the exact top-10 for weighted sampling and the advantage stops being significant, variance roughly doubles once seed selection itself gets a bit of randomness in it. This doesn't undo the main result (deterministic top-k is genuinely what any real campaign would deploy), but it's a fair warning that the size of PageRank's edge depends on picking the precise best nodes, not just "roughly the best ones."

### Node2Vec seed-selection, justified
- N2V-Centroid (`top_nodes_by_centroid`) reaches 96.1% infected on Facebook and holds up fine against the best classical methods (p>0.28). This is the dashboard default now.
- The legacy heuristic, N2V-Norm (`top_nodes_by_embedding`), only manages 69.1%. It loses to every other method (p<0.0001) and has about 18× the standard deviation of the largest classical method's, because it keeps picking peripheral, under-trained nodes once the graph gets big.

### Bottom line
**PageRank is the recommended centrality metric for influence maximisation on dense, real-world social networks.** It beat Degree, Betweenness, and Closeness on Facebook under standard top-k seed selection, and the margin holds up statistically. We didn't just take that at face value, either. The robustness check above shows the advantage gets shakier once seed selection is allowed to vary, and it also caught a tie-breaking artifact in how centrality-based seeding behaves on highly symmetric synthetic graphs (Large Diameter). Both are reported here rather than left out. Three extra seed-selection strategies, K-Core, Community-Aware, and Hybrid Composite, live in `improved_analysis.py` as original contributions on top of the base spec.

---

## Dependencies

See `requirements.txt`. Key libraries:

| Library | Purpose |
|---------|---------|
| networkx | Graph construction and centrality algorithms |
| streamlit | Browser-based interactive dashboard |
| pyvis | Interactive force-directed network rendering |
| plotly | Bar charts, heatmaps, scatter plots |
| node2vec | Neural graph embeddings |
| umap-learn | Dimensionality reduction |
| anthropic | LLM interpretation via Claude API |
| scipy | Statistical significance testing |
| pytest | Automated unit testing |

---

## License

Academic project, University of Liverpool COMP702. All datasets are publicly available under open licences.
