import os
import torch
import anndata as ad
import pickle
from pathlib import Path
from pipeline.core.models import ConditionedAutoencoder, ConditionedVectorFieldNet
from pipeline.analysis.regional import run_all_regional_analyses

out_dir = "exp_033_conditional_node_20260907_171542_1909643_position_leiden_integrated/global"
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

with open(os.path.join(out_dir, "checkpoints", "condition_encoder.pkl"), "rb") as f:
    enc = pickle.load(f)
real_names = enc.categories_[0]

adata = ad.read_h5ad("data/brain_aging_integrated_filtered.h5ad")
input_dim = adata.n_vars
hidden_dim = 64
condition_dim = len(real_names)

ae = ConditionedAutoencoder(input_dim=input_dim, condition_dim=condition_dim, hidden_dim=hidden_dim).to(device)
ae.load_state_dict(torch.load(os.path.join(out_dir, "checkpoints", "ae_model.pt"), map_location=device))
ae.eval()

# latent_dim is AE's hidden_dim (64). The internal hidden_dim of VF is likely 128 or what was in config
vf = ConditionedVectorFieldNet(latent_dim=hidden_dim, condition_dim=condition_dim, hidden_dim=128).to(device)
vf.load_state_dict(torch.load(os.path.join(out_dir, "checkpoints", "node_model.pt"), map_location=device))
vf.eval()

categories = []
cond_tensors_dict = {}
for i, name in enumerate(real_names):
    if str(name) == 'nan':
        continue
    cat_name = str(name)
    categories.append(cat_name)
    vec = torch.zeros(condition_dim)
    vec[i] = 1.0
    cond_tensors_dict[cat_name] = vec.unsqueeze(0)

z0 = torch.zeros(1, hidden_dim, device=device)
t_steps = torch.linspace(-0.5, 74.5, steps=76, device=device)

run_all_regional_analyses(
    ae=ae,
    vf=vf,
    categories=categories,
    cond_tensors=cond_tensors_dict,
    z0=z0,
    t_steps=t_steps,
    output_dir=Path(out_dir) / "regional_analysis_v2",
    gene_names=adata.var_names.tolist(),
    t_val_for_jacobian=30.0,
    top_n_genes=20
)
print("Finished generating absolute expression plots with real region names!")
