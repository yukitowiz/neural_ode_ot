import os
import torch
import anndata as ad
import pickle
import json
from pipeline.visualization.heatmaps import plot_hierarchical_clustermap, plot_hierarchical_clustermap_time_ordered, plot_hierarchical_clustermap_sindy_annotated

out_dir = "exp_031_streamlined_optimal_20260907_131735_1265852_position_leiden_integrated/global"
kinematics_dir = os.path.join(out_dir, "plots/kinematics")

# Load pred_x_node
checkpoint_data = torch.load(os.path.join(out_dir, "checkpoints", "pred_x_samples.pt"), map_location="cpu")
pred_x_node = checkpoint_data["pred_x_node"].numpy()

# Load adata
adata_train = ad.read_h5ad("data/brain_aging_integrated_filtered.h5ad")

# Load cluster labels
cluster_labels_path = os.path.join(out_dir, "cluster_labels_dyn_position_leiden_l1.pkl")
with open(cluster_labels_path, "rb") as f:
    cluster_labels = pickle.load(f)

# Load sindy results
sindy_results_path = os.path.join(out_dir, "grn/sindy_cluster_equations.json")
with open(sindy_results_path, "r") as f:
    sindy_results = json.load(f)

print("Generating hierarchical_clustermap_l1.png...")
plot_hierarchical_clustermap(
    pred_x_node,
    adata_train,
    kinematics_dir,
    n_genes_show=100,
    sindy_cluster_results=sindy_results,
    metric="cityblock",
    filename_suffix="_l1"
)

print("Generating hierarchical_clustermap_time_ordered_l1.png...")
plot_hierarchical_clustermap_time_ordered(
    pred_x_node,
    adata_train,
    kinematics_dir,
    n_genes_show=100,
    metric="cityblock",
    filename_suffix="_l1"
)

print("Generating hierarchical_clustermap_sindy_annotated_l1.png...")
plot_hierarchical_clustermap_sindy_annotated(
    pred_x_node,
    adata_train,
    kinematics_dir,
    cluster_labels=cluster_labels,
    sindy_cluster_results=sindy_results,
    n_genes_show=100,
    metric="cityblock",
    filename_suffix="_l1"
)
print("Done!")
