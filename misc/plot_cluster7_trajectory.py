import os
import torch
import anndata as ad
import matplotlib.pyplot as plt
import numpy as np

out_dir = "exp_031_streamlined_optimal_20260907_131735_1265852_position_leiden_integrated/global"

# Load pred_x_node
checkpoint_data = torch.load(os.path.join(out_dir, "checkpoints", "pred_x_samples.pt"), map_location="cpu")
# The actual key is usually mean_pred_x or pred_x_node
if "mean_pred_x" in checkpoint_data:
    pred_x_node = checkpoint_data["mean_pred_x"].numpy()
elif "pred_x_node" in checkpoint_data:
    pred_x_node = checkpoint_data["pred_x_node"].numpy()
else:
    # Just take the first tensor in the dict
    pred_x_node = list(checkpoint_data.values())[0].numpy()

# Ensure 2D shape [time, genes]
if pred_x_node.ndim == 3:
    pred_x_node = pred_x_node.squeeze()

# Load adata
adata = ad.read_h5ad("data/brain_aging_integrated_filtered.h5ad")
gene_names = adata.var_names.tolist()

# Genes of interest from Cluster 7
genes_to_plot = ["BDNF", "NOTCH1", "CYB561D1", "AKR7A3", "CEBPA"]

# Time steps
t_steps = np.linspace(-0.5, 74.5, pred_x_node.shape[0])

plt.figure(figsize=(10, 6))
colors = plt.cm.Set1.colors

for i, gene in enumerate(genes_to_plot):
    if gene in gene_names:
        idx = gene_names.index(gene)
        traj = pred_x_node[:, idx]
        plt.plot(t_steps, traj, label=gene, color=colors[i % len(colors)], linewidth=3)
    else:
        print(f"Gene {gene} not found.")

plt.title("NODE Predicted Trajectories (Cluster 7 Key Drivers)", fontsize=16, fontweight="bold")
plt.xlabel("Age", fontsize=14)
plt.ylabel("Expression Level", fontsize=14)
plt.grid(True, linestyle="--", alpha=0.6)
plt.legend(fontsize=12, loc="best")
plt.tight_layout()

save_path = os.path.join(out_dir, "plots/kinematics/cluster_7_drivers_trajectory.png")
os.makedirs(os.path.dirname(save_path), exist_ok=True)
plt.savefig(save_path, dpi=300)
print(f"Saved plot to {save_path}")
