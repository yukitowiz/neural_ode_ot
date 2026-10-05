#!/usr/bin/env python3
"""Figures aligned with the minimax/risk-decomposition/WFR study."""
from __future__ import annotations
import argparse
from pathlib import Path
import anndata as ad
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
try:
    from sampling_geometry import distance_to_design,largest_gap_mask
    from simulate_lifelong_anndata import age_to_scaled
except ImportError:
    from benchmark.lifelong_wfr_minimax_code.sampling_geometry import distance_to_design,largest_gap_mask
    from benchmark.lifelong_wfr_minimax_code.simulate_lifelong_anndata import age_to_scaled


def models(G): return sorted(k[6:] for k in G.layers if k.startswith('pred__'))
def array(x): return x.toarray() if hasattr(x,'toarray') else np.asarray(x)

def main():
    p=argparse.ArgumentParser(); p.add_argument('--observations',type=Path,required=True); p.add_argument('--predictions',type=Path,required=True); p.add_argument('--metrics',type=Path,required=True); p.add_argument('--output',type=Path,required=True); a=p.parse_args(); a.output.mkdir(parents=True,exist_ok=True)
    A=ad.read_h5ad(a.observations); G=ad.read_h5ad(a.predictions); M=pd.read_csv(a.metrics); ms=models(G)
    t=G.obs.age_scaled.to_numpy() if 'age_scaled' in G.obs.columns else age_to_scaled(G.obs.age_numerical)
    ot=A.obs.age_scaled.to_numpy() if 'age_scaled' in A.obs.columns else age_to_scaled(A.obs.age_numerical)
    truth=array(G.X)
    # 1 sampling design and geometry
    fig,ax=plt.subplots(1,2,figsize=(12,4))
    dataset_col = 'dataset' if 'dataset' in A.obs.columns else ('batch' if 'batch' in A.obs.columns else None)
    age_col = 'age_numerical' if 'age_numerical' in A.obs.columns else 'age_years'
    if dataset_col:
        for d,g in A.obs.groupby(dataset_col,observed=True):
            ax[0].hist(g[age_col],bins=35,alpha=.55,label=str(d))
            scaled_vals = g.age_scaled if 'age_scaled' in g.columns else age_to_scaled(g[age_col])
            ax[1].hist(scaled_vals,bins=35,alpha=.55,label=str(d))
    else:
        ax[0].hist(A.obs[age_col],bins=35,alpha=.55)
        scaled_vals = A.obs.age_scaled if 'age_scaled' in A.obs.columns else age_to_scaled(A.obs[age_col])
        ax[1].hist(scaled_vals,bins=35,alpha=.55)
    for x in ax: x.legend(frameon=False); x.set_ylabel('Samples')
    ax[0].set(title='Chronological-age design',xlabel='Age (years)'); ax[1].set(title='Model-time design',xlabel='Scaled age'); fig.tight_layout(); fig.savefig(a.output/'figure_01_sampling_design.png',dpi=180); plt.close(fig)
    # 2 expression heatmap
    X=array(A.X); idx=np.argsort(np.var(truth,axis=0))[-100:]; order=np.argsort(ot); z=X[order][:,idx].T; z=(z-z.mean(1,keepdims=True))/np.maximum(z.std(1,keepdims=True),1e-4)
    fig,ax=plt.subplots(figsize=(13,7)); im=ax.imshow(z,aspect='auto',cmap='coolwarm',vmin=-2.5,vmax=2.5); ax.set(title='Synthetic transcriptome landscape',xlabel='Samples ordered by age',ylabel='Top-variable genes'); fig.colorbar(im,ax=ax); fig.tight_layout(); fig.savefig(a.output/'figure_02_expression_landscape.png',dpi=180); plt.close(fig)
    # 3 selected gene gallery
    score=M.groupby('gene_index').agg(ISE=('ISE','max'),GapISE=('GapISE','max')).fillna(0); hi_var=np.argsort(np.var(truth,axis=0))[-2:]; ids=list(hi_var)+list(score.ISE.nlargest(2).index)+list(score.GapISE.nlargest(2).index); ids=list(dict.fromkeys(int(i) for i in ids))
    fig,axs=plt.subplots(int(np.ceil(len(ids)/2)),2,figsize=(13,3.7*np.ceil(len(ids)/2)),squeeze=False)
    for ax,j in zip(axs.flat,ids):
        ax.scatter(A.obs.age_scaled,X[:,j],s=9,alpha=.28,label='observed'); ax.plot(t,truth[:,j],color='black',lw=2,label='truth')
        for m in ms:
            pred=array(G.layers[f'pred__{m}'])[:,j]
            if np.isfinite(pred).any(): ax.plot(t,pred,lw=1.2,label=m)
            sk=f'std_seed__{m}'
            if sk in G.layers:
                sd=array(G.layers[sk])[:,j]; ax.fill_between(t,pred-1.96*sd,pred+1.96*sd,alpha=.08)
        ax.set(title=str(G.var.iloc[j].get('gene_symbol',G.var_names[j])),xlabel='Scaled age',ylabel='log1p(CPM)')
    for ax in axs.flat[len(ids):]: ax.axis('off')
    h,l=axs.flat[0].get_legend_handles_labels()
    if l: fig.legend(h,l,loc='upper center',ncol=min(6,len(l)),frameon=False)
    fig.tight_layout(rect=(0,0,1,.95)); fig.savefig(a.output/'figure_03_gene_gallery.png',dpi=180); plt.close(fig)
    # 4 error distributions
    measures=[c for c in ['ISE','GapISE','DISE'] if c in M]; fig,axs=plt.subplots(1,len(measures),figsize=(5*len(measures),4),squeeze=False)
    model_order=list(M.model.drop_duplicates())
    for ax,c in zip(axs.flat,measures): ax.boxplot([M.loc[M.model==m,c].dropna() for m in model_order],tick_labels=model_order,showfliers=False); ax.set_yscale('log'); ax.set_title(c); ax.tick_params(axis='x',rotation=35)
    fig.tight_layout(); fig.savefig(a.output/'figure_04_error_distributions.png',dpi=180); plt.close(fig)
    # 5 distance to design versus error/uncertainty
    dist=distance_to_design(t,ot); fig,axs=plt.subplots(1,2,figsize=(12,4))
    for m in ms:
        pred=array(G.layers[f'pred__{m}']); valid=np.isfinite(pred).all(1); err=np.nanmean(np.abs(pred-truth),axis=1); axs[0].scatter(dist[valid],err[valid],s=8,alpha=.3,label=m)
        sk=f'std_seed__{m}'
        if sk in G.layers: axs[1].scatter(dist,np.mean(array(G.layers[sk]),axis=1),s=8,alpha=.3,label=m)
        elif f'std__{m}' in G.layers: axs[1].scatter(dist,np.nanmean(array(G.layers[f'std__{m}']),axis=1),s=8,alpha=.3,label=m)
    axs[0].set(title='Error vs distance to observations',xlabel='Distance',ylabel='Mean absolute error'); axs[1].set(title='Uncertainty vs distance',xlabel='Distance',ylabel='Mean predictive SD')
    for ax in axs:
        h, l = ax.get_legend_handles_labels()
        if l: ax.legend(frameon=False,fontsize=7)
    fig.tight_layout(); fig.savefig(a.output/'figure_05_error_uncertainty_density.png',dpi=180); plt.close(fig)
    # 6 W0-W4 comparison and sensitivity proxy
    node_df = M[M.model.str.startswith('node_')]
    if len(node_df) > 0:
        q=node_df.groupby('model')[['ISE','GapISE','DISE']].median()
        if len(q) > 0:
            q.plot(kind='bar',figsize=(10,4)); plt.yscale('log'); plt.ylabel('Median error'); plt.title('W0-W4 regularization comparison'); plt.tight_layout(); plt.savefig(a.output/'figure_06_wfr_ablation.png',dpi=180); plt.close()
if __name__=='__main__': main()
