#!/usr/bin/env python3
"""Fit spline, GP, and W0-W4 NODE variants, then store predictions in H5AD."""
from __future__ import annotations
import argparse, json
from pathlib import Path
import anndata as ad
import numpy as np
import pandas as pd
from models import SplineModel,MaternGPModel,NeuralODEModel,node_config_for_variant
from metrics import gene_metrics,select_gene_panel


def main():
    p=argparse.ArgumentParser(); p.add_argument('--observations',type=Path,required=True); p.add_argument('--truth-grid',type=Path,required=True); p.add_argument('--output',type=Path,required=True)
    p.add_argument('--gene-panel',type=int,default=2000); p.add_argument('--gp-genes',type=int,default=300); p.add_argument('--models',nargs='+',default=['spline','gp','W0','W1','W2','W3','W4'])
    p.add_argument('--epochs',type=int,default=500); p.add_argument('--seeds',type=int,default=1); p.add_argument('--device',default='cpu')
    a=p.parse_args(); a.output.mkdir(parents=True,exist_ok=True)
    obs=ad.read_h5ad(a.observations); truth=ad.read_h5ad(a.truth_grid); panel=select_gene_panel(obs,truth,min(a.gene_panel,truth.n_vars))
    t=obs.obs.age_scaled.to_numpy(); grid=truth.obs.age_scaled.to_numpy(); y=np.asarray(obs.X)[:,panel]; ytrue=np.asarray(truth.X)[:,panel]
    out=truth[:,panel].copy(); allm=[]; diag=[]
    if 'spline' in a.models:
        m=SplineModel().fit(t,y); pred,std=m.predict(grid,True); out.layers['pred__spline']=pred; allm.append(gene_metrics('spline',pred,ytrue,grid,t,std))
    if 'gp' in a.models:
        k=min(a.gp_genes,len(panel)); m=MaternGPModel().fit(t,y[:,:k]); pred,std=m.predict(grid,True)
        full=np.full_like(ytrue,np.nan); fs=np.full_like(ytrue,np.nan); full[:,:k]=pred; fs[:,:k]=std; out.layers['pred__matern_gp']=full; out.layers['std__matern_gp']=fs
        z=gene_metrics('matern_gp',pred,ytrue[:,:k],grid,t,std); allm.append(z)
    for variant in ['W0','W1','W2','W3','W4']:
        if variant not in a.models: continue
        preds=[]
        for seed in range(a.seeds):
            cfg=node_config_for_variant(variant,epochs=a.epochs,seed=seed,device=a.device); m=NeuralODEModel(cfg).fit(t,y); pred,_=m.predict(grid); preds.append(pred); d=m.diagnostics(grid); d.update(model=f'node_{variant.lower()}',seed=seed); diag.append(d)
        arr=np.stack(preds); mean=arr.mean(0); std=arr.std(0) if len(arr)>1 else np.zeros_like(mean)
        key=f'node_{variant.lower()}'; out.layers[f'pred__{key}']=mean; out.layers[f'std_seed__{key}']=std; allm.append(gene_metrics(key,mean,ytrue,grid,t,std if len(arr)>1 else None))
    out.uns['gene_panel_original_indices']=panel.tolist(); out.write_h5ad(a.output/'truth_grid_with_predictions.h5ad',compression='gzip')
    pd.concat(allm,ignore_index=True).to_csv(a.output/'gene_metrics.csv',index=False); pd.DataFrame(diag).to_csv(a.output/'node_diagnostics.csv',index=False)
    pd.DataFrame({'gene_id':truth.var_names[panel]}).to_csv(a.output/'gene_panel.csv',index=False)
if __name__=='__main__': main()
