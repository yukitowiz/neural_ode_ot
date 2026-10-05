"""Ground-truth metrics, uncertainty calibration, and gene selection."""
from __future__ import annotations
import numpy as np
import pandas as pd
try:
    from sampling_geometry import distance_to_design, largest_gap_mask
except ImportError:
    from benchmark.lifelong_wfr_minimax_code.sampling_geometry import distance_to_design, largest_gap_mask


def trapz_mean(x,t,mask=None):
    if mask is not None: x=x[mask]; t=t[mask]
    if len(t)<2: return np.nan
    return np.trapz(x,t)/(t[-1]-t[0])


def gene_metrics(model,pred,truth,t,observed_t,std=None,gene_names=None):
    pred=np.asarray(pred); truth=np.asarray(truth); t=np.asarray(t)
    gap=largest_gap_mask(t,observed_t); dp=np.gradient(pred,t,axis=0); dt=np.gradient(truth,t,axis=0)
    rows=[]
    for g in range(pred.shape[1]):
        e=(pred[:,g]-truth[:,g])**2
        row={'model':model,'gene_index':g}
        if gene_names is not None and g < len(gene_names):
            row['gene_id'] = gene_names[g]
        row.update({
            'ISE':trapz_mean(e,t),'GapISE':trapz_mean(e,t,gap),'DISE':trapz_mean((dp[:,g]-dt[:,g])**2,t),
            'peak_age_error':abs(t[np.argmax(pred[:,g])]-t[np.argmax(truth[:,g])]),
            'turning_point_error':abs(np.sum(np.diff(np.sign(dp[:,g]))!=0)-np.sum(np.diff(np.sign(dt[:,g]))!=0))
        })
        if std is not None:
            lo=pred[:,g]-1.96*std[:,g]; hi=pred[:,g]+1.96*std[:,g]
            row['coverage']=np.mean((truth[:,g]>=lo)&(truth[:,g]<=hi)); row['gap_coverage']=np.mean(((truth[:,g]>=lo)&(truth[:,g]<=hi))[gap]) if gap.any() else np.nan
            row['interval_width']=np.mean(hi-lo); row['error_uncertainty_corr']=np.corrcoef(np.abs(pred[:,g]-truth[:,g]),std[:,g])[0,1]
        rows.append(row)
    return pd.DataFrame(rows)


def select_gene_panel(obs,truth,n=2000,seed=0):
    """Stratified panel: high/low variance, each family, and random genes."""
    rng=np.random.default_rng(seed); v=np.var(np.asarray(truth.X),axis=0); chosen=set(np.argsort(v)[-min(n//4,len(v)):]); chosen.update(np.argsort(v)[:min(n//10,len(v))])
    fam=truth.var.get('trajectory_family')
    if fam is not None:
        each=max(1,n//(2*max(1,fam.nunique())))
        for name in fam.unique():
            ids=np.flatnonzero(fam.to_numpy()==name); chosen.update(rng.choice(ids,min(each,len(ids)),replace=False))
    remaining=np.setdiff1d(np.arange(len(v)),np.fromiter(chosen,int)); need=max(0,n-len(chosen))
    if need: chosen.update(rng.choice(remaining,min(need,len(remaining)),replace=False))
    return np.array(sorted(chosen))[:n]
