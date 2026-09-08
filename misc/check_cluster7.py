import os
import torch
import anndata as ad
import matplotlib.pyplot as plt
import numpy as np
import pickle

out_dir = "exp_031_streamlined_optimal_20260907_131735_1265852_position_leiden_integrated/global"

# Check the values
checkpoint_data = torch.load(os.path.join(out_dir, "checkpoints", "pred_x_samples.pt"), map_location="cpu")
pred_x_node = list(checkpoint_data.values())[0].numpy()
if pred_x_node.ndim == 3:
    pred_x_node = pred_x_node.squeeze()

adata = ad.read_h5ad("data/brain_aging_integrated_filtered.h5ad")
gene_names = adata.var_names.tolist()

genes_to_plot = ["BDNF", "NOTCH1"]

for gene in genes_to_plot:
    idx = gene_names.index(gene)
    traj = pred_x_node[:, idx]
    print(f"{gene} trajectory:")
    print(f"Age 0: {traj[0]:.3f}, Age 35: {traj[len(traj)//2]:.3f}, Age 70: {traj[-1]:.3f}")

