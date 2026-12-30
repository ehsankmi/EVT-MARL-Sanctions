"""
network_sim.py
--------------
Illustrative network and shock generator for the heavy-tailed shock demo.

Network: Barabasi-Albert scale-free graph. Each agent has a risk-bearing
capacity drawn uniformly from [10, 50].

Shocks: each agent receives an independent classical Pareto shock with tail
index `shape_param` (alpha) and scale `threshold` (the minimum shock size).
Note: this is sampling from a Pareto law; it is not a peaks-over-threshold
estimation and it uses no real data.

Failure rule: an agent fails if its load exceeds its capacity. By default
(spillover = 0) failures are independent and the graph edges play no role.
If spillover > 0, a failed agent passes a fraction `spillover` of its load,
split equally, to its surviving neighbours; this can trigger further failures
(a simple, illustrative load-redistribution cascade).
"""
from collections import defaultdict

import networkx as nx
import numpy as np


def generate_agent_network(n_agents=50, m_edges=2):
    """Scale-free (Barabasi-Albert) network with random agent capacities."""
    G = nx.barabasi_albert_graph(n_agents, m_edges)

    # Assign an initial risk-bearing capacity to each agent
    for node in G.nodes():
        G.nodes[node]['capacity'] = np.random.uniform(10, 50)
        G.nodes[node]['risk_state'] = 'Safe'

    return G


def apply_evt_shock(G, threshold, shape_param, spillover=0.0):
    """
    Apply independent Pareto shocks, then (optionally) a load-redistribution cascade.

    threshold   : Pareto scale (minimum shock size)
    shape_param : Pareto tail index alpha (smaller = heavier tail; xi = 1/alpha)
    spillover   : fraction of a failed agent's load passed to surviving neighbours
    """
    nodes = list(G.nodes())
    shocks = (np.random.pareto(shape_param, len(nodes)) + 1) * threshold

    load = {node: shocks[i] for i, node in enumerate(nodes)}
    capacity = {node: G.nodes[node]['capacity'] for node in nodes}

    failed = set()
    newly = {node for node in nodes if load[node] > capacity[node]}

    while newly:
        failed |= newly
        if spillover <= 0:
            break
        extra = defaultdict(float)
        for f in newly:
            alive = [nb for nb in G.neighbors(f) if nb not in failed]
            if alive:
                share = spillover * load[f] / len(alive)
                for nb in alive:
                    extra[nb] += share
        newly = set()
        for nb, add in extra.items():
            load[nb] += add
            if load[nb] > capacity[nb]:
                newly.add(nb)

    failed_nodes = [node for node in nodes if node in failed]
    for node in nodes:
        G.nodes[node]['risk_state'] = 'Failed' if node in failed else 'Safe'

    return G, failed_nodes, shocks
