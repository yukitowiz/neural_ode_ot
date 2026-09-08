with open("pipeline/visualization/heatmaps.py", "r") as f:
    hm_content = f.read()

import re

# Update signature for plot_hierarchical_clustermap
hm_content = hm_content.replace(
    "novel_markers: list | None = None,\n) -> None:",
    "novel_markers: list | None = None,\n    metric: str = \"euclidean\",\n) -> None:"
)

# Update the first sns.clustermap
hm_content = re.sub(
    r'(g = sns\.clustermap\([^)]*?)(\s+cmap="RdBu_r")',
    r'\1\n        metric=metric,\2',
    hm_content,
    flags=re.DOTALL
)

with open("pipeline/visualization/heatmaps.py", "w") as f:
    f.write(hm_content)
