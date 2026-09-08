import os
import torch
import numpy as np
import anndata as ad
from pipeline.visualization.networks import plot_causal_network

out_dir = "exp_031_streamlined_optimal_20260907_131735_1265852_position_leiden_integrated/global"
mat_path = os.path.join(out_dir, "granger_pvalue_matrix.csv")
g_mat = np.loadtxt(mat_path, delimiter=",")

# Load pred_x and adata to get the exact gene names
checkpoint_data = torch.load(os.path.join(out_dir, "checkpoints", "pred_x_samples.pt"), map_location="cpu")
mean_pred_x = checkpoint_data["mean_pred_x"].numpy()

adata_train = ad.read_h5ad("data/brain_aging_integrated_filtered.h5ad")

gene_count = g_mat.shape[0]
top_v_idx = np.argsort(np.var(mean_pred_x, axis=0))[::-1][:gene_count]
selected_names = [adata_train.var_names[i] for i in top_v_idx]

plot_causal_network(
    g_mat,
    selected_names,
    p_threshold=0.05,
    out_dir=out_dir,
)
print("Redrew causal_network.png successfully.")
