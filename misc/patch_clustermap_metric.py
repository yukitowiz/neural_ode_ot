import re

# 1. Update config.py
with open("pipeline/config.py", "r") as f:
    config_content = f.read()

config_content = config_content.replace(
    "    hierarchical_clustermap_sindy_annotated: bool = True",
    "    hierarchical_clustermap_sindy_annotated: bool = True\n    clustermap_metric: str = \"cityblock\"  # L1 distance for clustering in heatmaps",
)

with open("pipeline/config.py", "w") as f:
    f.write(config_content)

# 2. Update heatmaps.py
with open("pipeline/visualization/heatmaps.py", "r") as f:
    hm_content = f.read()

# Add metric argument to plot_hierarchical_clustermap
hm_content = hm_content.replace(
    "n_genes_show: int = 100,\n) -> None:",
    "n_genes_show: int = 100,\n    metric: str = \"euclidean\",\n) -> None:"
)

# Update sns.clustermap calls (there are 3)
hm_content = re.sub(
    r'(g = sns\.clustermap\([^)]*?)(\s+cmap="vlag")',
    r'\1\n        metric=metric,\2',
    hm_content,
    flags=re.DOTALL
)

with open("pipeline/visualization/heatmaps.py", "w") as f:
    f.write(hm_content)

# 3. Update workflow.py
with open("pipeline/workflow.py", "r") as f:
    wf_content = f.read()

wf_content = wf_content.replace(
    "                        n_genes_show=self.cfg.plots.top_n_heatmap,\n                    )",
    "                        n_genes_show=self.cfg.plots.top_n_heatmap,\n                        metric=self.cfg.plots.clustermap_metric,\n                    )"
)

wf_content = wf_content.replace(
    "                        n_genes_show=self.cfg.plots.top_n_heatmap,\n                    )",
    "                        n_genes_show=self.cfg.plots.top_n_heatmap,\n                        metric=self.cfg.plots.clustermap_metric,\n                    )"
)

with open("pipeline/workflow.py", "w") as f:
    f.write(wf_content)

