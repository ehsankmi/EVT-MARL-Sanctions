import random
import streamlit as st
import networkx as nx
import matplotlib.pyplot as plt
import numpy as np
from core.network_sim import generate_agent_network, apply_evt_shock

# Page configuration
st.set_page_config(page_title="Heavy-tailed shock cascade demo", layout="wide")
st.title("Illustrative demo: heavy-tailed shocks on a random network")
st.warning(
    "This is a simple educational illustration. It does not run the multi-agent "
    "reinforcement learning experiments, the CVaR penalty, the real USD/IRR data or "
    "the results of the accompanying preprint, and it should not be used as "
    "evidence for them."
)

# Parameter panel
st.sidebar.header("Environment and risk parameters")
seed = st.sidebar.number_input(
    "Random seed (reproducibility)", min_value=0, max_value=100000, value=42, step=1
)
n_agents = st.sidebar.slider("Number of agents (network size)", 20, 150, 50)
shape_param = st.sidebar.slider("Tail index alpha (Pareto)", 1.1, 4.0, 2.0, step=0.1)
st.sidebar.caption("Smaller alpha means a heavier tail (xi = 1/alpha).")
threshold = st.sidebar.slider("Shock scale (minimum shock size)", 1, 30, 5)
spillover = st.sidebar.slider("Spillover fraction", 0.0, 1.0, 0.0, step=0.05)
st.sidebar.caption(
    "0 = independent failures: the network edges play no role. "
    "Above 0, a failed agent passes this fraction of its load to its surviving "
    "neighbours, which can trigger further failures (a simple illustrative rule)."
)

# Reproducibility: seed the two common random number generators
random.seed(int(seed))
np.random.seed(int(seed))

# Run the simulation
G = generate_agent_network(n_agents)
G, failed_nodes, shocks = apply_evt_shock(G, threshold, shape_param, spillover)

# Page layout
col1, col2 = st.columns([2, 1])

with col1:
    st.subheader("Network topology and agent status")
    fig, ax = plt.subplots(figsize=(10, 6))
    pos = nx.spring_layout(G, seed=42)

    # Colour by failed or safe state
    color_map = ['#FF4B4B' if G.nodes[node]['risk_state'] == 'Failed' else '#00CC96' for node in G]
    node_sizes = [G.nodes[node]['capacity'] * 10 for node in G]

    nx.draw(G, pos, node_color=color_map, node_size=node_sizes,
            with_labels=False, ax=ax, edge_color='#E0E0E0', alpha=0.9)
    st.pyplot(fig)

with col2:
    st.subheader("Failure metrics")
    failure_rate = (len(failed_nodes) / n_agents) * 100

    st.metric(label="Failed agents", value=f"{len(failed_nodes)} / {n_agents}")
    st.metric(label="Failure rate", value=f"{failure_rate:.1f}%")
    st.metric(label="Largest initial shock", value=f"{np.max(shocks):.2f}")

    st.markdown("---")
    st.markdown("**Colour legend:**")
    st.markdown("🟢 **Green:** load stays below the agent's capacity")
    st.markdown("🔴 **Red:** failed (load exceeds capacity; with spillover above 0 this includes cascaded failures)")
