with open("pipeline/workflow.py", "r") as f:
    wf_content = f.read()

wf_content = wf_content.replace(
    "                        if \"sindy_cluster_results\" in locals()\n                        else None,",
    "                        if \"sindy_cluster_results\" in locals()\n                        else None,\n                        metric=self.cfg.plots.clustermap_metric,"
)

with open("pipeline/workflow.py", "w") as f:
    f.write(wf_content)
