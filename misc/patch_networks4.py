import re

with open("pipeline/visualization/networks.py", "r") as f:
    content = f.read()

# Make node sizes much more distinct by using power scaling
content = content.replace(
    "node_sizes_dict = {node: 1000 + 4000 * (out_degrees.get(node, 0) / max_out_deg) for node in G_plot.nodes()}",
    "node_sizes_dict = {node: 800 + 8000 * ((out_degrees.get(node, 0) / max_out_deg) ** 1.8) for node in G_plot.nodes()}"
)

# Decrease alpha for edges
content = content.replace(
    "edge_vmin=0, edge_vmax=max_w, alpha=0.8, connectionstyle",
    "edge_vmin=0, edge_vmax=max_w, alpha=0.45, connectionstyle"
)

# Also increase arrowsize slightly so it's clearer
content = content.replace(
    "arrowsize=25, edge_color",
    "arrowsize=20, edge_color"
)

with open("pipeline/visualization/networks.py", "w") as f:
    f.write(content)
