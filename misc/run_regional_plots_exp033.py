import os
import torch
import anndata as ad
import pickle
from pathlib import Path
from pipeline.core.models import VAE, ConditionalNeuralODE
from pipeline.analysis.regional import run_all_regional_analyses
import yaml
from types import SimpleNamespace

out_dir = "exp_033_conditional_node_20260907_171542_1909643_position_leiden_integrated/global"
cfg_path = "experiments/configs/exp_033_conditional_node.yaml"

# Load config roughly
class Dict2Obj(object):
    def __init__(self, dictionary):
        for key in dictionary:
            setattr(self, key, dictionary[key])

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Load encoder to get names
with open(os.path.join(out_dir, "checkpoints", "condition_encoder.pkl"), "rb") as f:
    enc = pickle.load(f)
real_names = enc.categories_[0]

# Load models
# Wait, I need the dimensions. 
# Looking at standard runs: input_dim=11746, hidden_dim=50
adata = ad.read_h5ad("data/brain_aging_integrated_filtered.h5ad")
input_dim = adata.n_vars
hidden_dim = 50 # typical
condition_dim = len(real_names)

ae = VAE(input_dim=input_dim, hidden_dim=hidden_dim).to(device)
ae.load_state_dict(torch.load(os.path.join(out_dir, "checkpoints", "ae_model.pt"), map_location=device))
ae.eval()

vf = ConditionalNeuralODE(hidden_dim=hidden_dim, condition_dim=condition_dim).to(device)
vf.load_state_dict(torch.load(os.path.join(out_dir, "checkpoints", "node_model.pt"), map_location=device))
vf.eval()

# Construct cond tensors
categories = []
cond_tensors_dict = {}
# Create one-hot vectors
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
