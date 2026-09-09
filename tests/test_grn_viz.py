import os
import torch
import pandas as pd
import anndata as ad
from pipeline.visualization.grn_viz import plot_kinematic_pathways

base_dir = "/home/yamamoto/workspace/brain/neural_ode_ot/exp_031_streamlined_optimal_20260907_131735_1265852_position_leiden_integrated/global"

# Load data
go_res_df = pd.read_csv(f"{base_dir}/grn/go_enrichr_results.csv")
adata_train = ad.read_h5ad(f"{base_dir}/checkpoints/grn_adata.h5ad") if os.path.exists(f"{base_dir}/checkpoints/grn_adata.h5ad") else None

if adata_train is None:
    # If grn_adata doesn't exist, we'll try to find any adata that matches the features
    print("grn_adata.h5ad not found, trying to load full brain_aging_integrated.h5ad...")
    adata_train = ad.read_h5ad("data/brain_aging_integrated.h5ad", backed='r')

ckpt = torch.load(f"{base_dir}/checkpoints/pred_x_samples.pt", map_location="cpu", weights_only=False)
mean_pred_x = ckpt["mean_pred_x"].numpy()

t_cont = torch.load(f"{base_dir}/checkpoints/t_continuous.pt", map_location="cpu", weights_only=False)
t_plot = t_cont.numpy()

out_dir = f"{base_dir}/grn"
plot_kinematic_pathways(go_res_df, adata_train, mean_pred_x, t_plot, out_dir, top_n=5)
print("Finished plotting!")
