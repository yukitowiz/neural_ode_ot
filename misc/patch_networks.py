with open("pipeline/visualization/networks.py", "r") as f:
    content = f.read()

import re

old_draw_code = """    # Draw nodes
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
    )"""

new_draw_code = """    # Calculate out-degree for node sizes (to highlight drivers)
    out_degrees = dict(G.out_degree())
    max_out_deg = max(out_degrees.values()) if out_degrees else 1
    node_sizes = [1000 + 3000 * (out_degrees[n] / max_out_deg) for n in G.nodes()]
    
    # Calculate in-degree for node colors (to highlight targets)
    in_degrees = dict(G.in_degree())
    
    # Filter edges to reduce hairball: keep only top 10% most significant edges, or at most 3 per node
    # Actually, let's just color edges by weight and use an alpha
    edges = G.edges()
    weights = [G[u][v]["weight"] for u, v in edges]
    
    # Thresholding: If there are too many edges (> 3 * n), keep only the top ones to make it readable
    if len(edges) > 3 * n:
        threshold_weight = np.percentile(weights, max(0, 100 - (300 * n / len(edges))))
        filtered_edges = [(u, v) for u, v in edges if G[u][v]["weight"] >= threshold_weight]
        G_plot = G.edge_subgraph(filtered_edges).copy()
        # Add back isolated nodes so they still appear
        for n_node in G.nodes():
            if n_node not in G_plot:
                G_plot.add_node(n_node)
    else:
        G_plot = G

    pos = nx.spring_layout(G_plot, k=1.5, iterations=50, seed=42)
    
    edges_plot = G_plot.edges()
    weights_plot = [G_plot[u][v]["weight"] for u, v in edges_plot]
    max_w = max(weights_plot) if weights_plot else 1
    normalized_weights = [1.0 + 3.0 * (w / max_w) for w in weights_plot]
    
    # Draw nodes
    nx.draw_networkx_nodes(G_plot, pos, node_size=node_sizes, node_color="lightblue", edgecolors="white", alpha=0.9)
    nx.draw_networkx_labels(G_plot, pos, font_size=9, font_weight="bold")
    
    # Draw edges with color map based on significance
    edge_draw = nx.draw_networkx_edges(
        G_plot, pos, edgelist=edges_plot, width=normalized_weights, 
        arrowsize=20, edge_color=weights_plot, edge_cmap=plt.cm.magma_r, 
        edge_vmin=0, edge_vmax=max_w, alpha=0.7, connectionstyle="arc3,rad=0.1"
    )"""

content = content.replace(old_draw_code, new_draw_code)

with open("pipeline/visualization/networks.py", "w") as f:
    f.write(content)
