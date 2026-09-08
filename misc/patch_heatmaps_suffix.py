with open("pipeline/visualization/heatmaps.py", "r") as f:
    content = f.read()

import re

# Add filename_suffix parameter
content = content.replace(
    "    metric: str = \"euclidean\",\n) -> None:",
    "    metric: str = \"euclidean\",\n    filename_suffix: str = \"\",\n) -> None:"
)

content = content.replace(
    "g.savefig(os.path.join(out_dir, \"hierarchical_clustermap.png\")",
    "g.savefig(os.path.join(out_dir, f\"hierarchical_clustermap{filename_suffix}.png\")"
)

content = content.replace(
    "g.savefig(os.path.join(out_dir, \"hierarchical_clustermap_time_ordered.png\")",
    "g.savefig(os.path.join(out_dir, f\"hierarchical_clustermap_time_ordered{filename_suffix}.png\")"
)

content = content.replace(
    "g.savefig(os.path.join(out_dir, \"hierarchical_clustermap_sindy_annotated.png\")",
    "g.savefig(os.path.join(out_dir, f\"hierarchical_clustermap_sindy_annotated{filename_suffix}.png\")"
)

with open("pipeline/visualization/heatmaps.py", "w") as f:
    f.write(content)
