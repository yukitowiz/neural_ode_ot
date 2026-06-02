from __future__ import annotations

import os
import numpy as np
import matplotlib.pyplot as plt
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
    try:
        import networkx as nx
    except ImportError:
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
    
    # Draw nodes
    nx.draw_networkx_nodes(G, pos, node_size=2000, node_color="lightblue", alpha=0.8)
    nx.draw_networkx_labels(G, pos, font_size=10, font_weight="bold")
    
    # Draw edges with varying thickness based on significance
    edges = G.edges()
    weights = [G[u][v]["weight"] for u, v in edges]
    max_w = max(weights) if weights else 1
    normalized_weights = [3 * (w / max_w) for w in weights]
    
    nx.draw_networkx_edges(
        G, pos, edgelist=edges, width=normalized_weights, 
        arrowsize=20, edge_color="gray", alpha=0.6, connectionstyle="arc3,rad=0.1"
    )

    plt.title(f"Granger Causality Network (p < {p_threshold})\nArrows indicate inferred direction of causality", 
              fontsize=14, fontweight="bold")
    plt.axis("off")
    
    p = os.path.join(out_dir, "causal_network.png")
    save_plot(plt.gcf(), p)
    plt.close()
