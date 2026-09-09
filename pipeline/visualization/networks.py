from __future__ import annotations

import os
import numpy as np
import matplotlib.pyplot as plt

try:
    import networkx as nx
except ImportError:
    nx = None

from .base import save_plot


def plot_causal_network(
    g_mat: np.ndarray,
    gene_names: list[str],
    p_threshold: float,
    out_dir: str,
) -> None:
    """
    Visualizes Granger causality matrix as a directed network diagram.
    Significant causal edges (p < p_threshold) are drawn as arrows.
    """
    if nx is None:
        print("[WARN] networkx not installed; skipping plot_causal_network.")
        return

    # Create directed graph
    G = nx.DiGraph()
    n = len(gene_names)

    # Add nodes
    for name in gene_names:
        G.add_node(name)

    # Add edges where p < p_threshold
    # g_mat[i, j] typically represents j causing i (statsmodels convention)
    for j in range(n):
        for i in range(n):
            if i == j:
                continue
            p_val = g_mat[i, j]
            if p_val < p_threshold:
                # Add edge with weight based on significance
                weight = -np.log10(p_val + 1e-10)
                G.add_edge(gene_names[j], gene_names[i], weight=weight, p_val=p_val)

    if G.number_of_edges() == 0:
        print(f"[INFO] No significant causal edges found at p < {p_threshold}")
        return

    # Visualization
    plt.figure(figsize=(12, 10))
    pos = nx.spring_layout(G, k=1.0, iterations=50, seed=42)

    # Filter edges to reduce hairball
    edges = G.edges()
    weights = [G[u][v]["weight"] for u, v in edges]

    if len(edges) > 3 * n:
        threshold_weight = np.percentile(weights, max(0, 100 - (300 * n / len(edges))))
        filtered_edges = [
            (u, v) for u, v in edges if G[u][v]["weight"] >= threshold_weight
        ]
        G_plot = G.edge_subgraph(filtered_edges).copy()
        for n_node in G.nodes():
            if n_node not in G_plot:
                G_plot.add_node(n_node)
    else:
        G_plot = G

    # Calculate out-degree on the FILTERED graph for node sizes
    out_degrees = dict(G_plot.out_degree())
    max_out_deg = max(out_degrees.values()) if out_degrees else 1
    # Node size scaling based on out-degree
    node_sizes_dict = {
        node: 800 + 8000 * ((out_degrees.get(node, 0) / max_out_deg) ** 1.8)
        for node in G_plot.nodes()
    }
    node_sizes_list = [node_sizes_dict[node] for node in G_plot.nodes()]

    pos = nx.spring_layout(G_plot, k=2.0, iterations=100, seed=42)

    edges_plot = G_plot.edges()
    weights_plot = [G_plot[u][v]["weight"] for u, v in edges_plot]
    max_w = max(weights_plot) if weights_plot else 1
    normalized_weights = [1.0 + 3.0 * (w / max_w) for w in weights_plot]

    # Draw nodes
    nx.draw_networkx_nodes(
        G_plot,
        pos,
        node_size=node_sizes_list,
        node_color="lightblue",
        edgecolors="white",
        alpha=0.9,
    )
    nx.draw_networkx_labels(G_plot, pos, font_size=10, font_weight="bold")

    # Draw edges: MUST pass node_size so arrows terminate at the boundary
    edge_draw = nx.draw_networkx_edges(
        G_plot,
        pos,
        edgelist=list(edges_plot),
        width=normalized_weights,
        arrowsize=20,
        edge_color=weights_plot,
        edge_cmap=plt.cm.magma_r,
        edge_vmin=0,
        edge_vmax=max_w,
        alpha=0.45,
        connectionstyle="arc3,rad=0.1",
        node_size=node_sizes_list,
        arrowstyle="-|>",
    )

    plt.title(
        f"Granger Causality Network (p < {p_threshold})\nArrows indicate inferred direction of causality",
        fontsize=14,
        fontweight="bold",
    )
    plt.axis("off")

    p = os.path.join(out_dir, "causal_network.png")
    save_plot(plt.gcf(), p)
    plt.close()
