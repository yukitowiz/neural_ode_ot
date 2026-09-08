with open("pipeline/visualization/networks.py", "r") as f:
    content = f.read()

content = content.replace("edgelist=edges_plot", "edgelist=list(edges_plot)")

with open("pipeline/visualization/networks.py", "w") as f:
    f.write(content)
