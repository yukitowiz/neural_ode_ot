#!/usr/bin/env python3
"""Transcriptome-scale cross-sectional simulation for the minimax/WFR study.

The primary estimand is the covariate-adjusted cross-sectional mean m_g(t),
not an individual donor's longitudinal trajectory. Outputs are AnnData files.
"""
from __future__ import annotations
import argparse, json
from dataclasses import dataclass, asdict
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import sparse
import anndata as ad
try:
    from sampling_geometry import sampling_geometry
except ImportError:
    from benchmark.lifelong_wfr_minimax_code.sampling_geometry import sampling_geometry


@dataclass
class Config:
    n_genes: int = 20_000
    n_samples: int = 1_000
    n_grid: int = 401
    n_basis: int = 12
    scenario: str = 'brainspan_gtex_like'
    replicate: int = 0
    noise_sd: float = 0.18
    heteroscedasticity: float = 0.35
    dispersion_median: float = 18.0
    dataset_offset_sd: float = 0.18
    dataset_scale_sd: float = 0.06
    confounding_strength: float = 1.0
    region_effect_sd: float = 0.10
    donor_effect_sd: float = 0.08
    count_layer: bool = True
    age_template_csv: str | None = None
    branch_age: float | None = None


def get_gene_names(n_genes: int) -> list[str]:
    """Retrieve real human brain protein-coding gene symbols if available, prepending known markers."""
    repo_root = Path(__file__).resolve().parent.parent.parent
    gene_txt = repo_root / "data" / "protein-coding_gene.txt"
    markers_json = repo_root / "data" / "known_plasticity_markers.json"

    symbols = []
    if markers_json.exists():
        try:
            with open(markers_json) as f:
                symbols.extend(json.load(f).get("markers", []))
        except (OSError, json.JSONDecodeError) as e:
            print(f"[WARNING] Failed to load markers from {markers_json}: {e}")

    if gene_txt.exists():
        try:
            df = pd.read_csv(gene_txt, sep="\t", low_memory=False)
            extra = [s for s in df["symbol"].dropna().unique().tolist() if s not in symbols]
            symbols.extend(extra)
        except (OSError, pd.errors.EmptyDataError, pd.errors.ParserError, KeyError) as e:
            print(f"[WARNING] Failed to parse {gene_txt}: {e}")

    if len(symbols) < n_genes:
        symbols.extend([f"SIMGENE{i:05d}" for i in range(len(symbols), n_genes)])
    return symbols[:n_genes]


def age_to_scaled(age_years):
    age_years = np.asarray(age_years, dtype=float)
    conception_days = np.maximum((age_years + 0.75) * 365.25, 7.0)
    lo, hi = np.log2(7.0), np.log2(90.75 * 365.25)
    return np.clip((np.log2(conception_days) - lo) / (hi - lo), 0, 1)


def scaled_to_age(t):
    t = np.asarray(t, dtype=float)
    lo, hi = np.log2(7.0), np.log2(90.75 * 365.25)
    return np.power(2.0, lo + t * (hi - lo)) / 365.25 - 0.75


def sample_design(cfg, rng):
    n = cfg.n_samples
    if cfg.age_template_csv:
        frame = pd.read_csv(cfg.age_template_csv)
        if not {'age_years', 'dataset'} <= set(frame):
            raise ValueError('age template requires age_years and dataset')
        idx = rng.choice(len(frame), n, replace=len(frame) < n)
        obs = frame.iloc[idx].reset_index(drop=True).copy()
    else:
        if cfg.scenario == 'uniform':
            age = rng.uniform(-0.65, 90, n)
        elif cfg.scenario == 'early_sparse':
            ne = int(.2*n); age = np.r_[-.65+rng.beta(1.3,2.8,ne)*25.65, 20+rng.beta(2.2,1.8,n-ne)*70]
        elif cfg.scenario == 'adult_sparse':
            ne = int(.75*n); age = np.r_[-.65+rng.beta(.8,2.0,ne)*30.65, 25+rng.beta(1.6,2.5,n-ne)*65]
        elif cfg.scenario == 'central_gap':
            nl = int(.38*n); age = np.r_[rng.uniform(-.65,12,nl), rng.uniform(35,90,n-nl)]
        elif cfg.scenario == 'brainspan_gtex_like':
            nb = int(.34*n)
            pre = -.65+rng.beta(1.4,1.8,int(.42*nb))*.65
            child = rng.beta(.65,2.3,int(.38*nb))*18
            young = 12+rng.beta(1.2,2.5,nb-len(pre)-len(child))*28
            adult = 20+rng.beta(2.0,1.5,n-nb)*70
            age = np.r_[pre, child, young, adult]
        elif cfg.scenario == 'oracle_dense':
            age = scaled_to_age(np.linspace(0, 1, n))
        else:
            raise ValueError(f'unknown scenario: {cfg.scenario}')
        # Controlled dataset-age overlap. confounding_strength=1 approximates
        # BrainSpan/GTEx separation; 0 makes dataset independent of age.
        p_gtex_age = 1 / (1 + np.exp(-(age - 22) / 5))
        p_gtex = .5 + cfg.confounding_strength * (p_gtex_age - .5)
        dataset = np.where(rng.random(n) < p_gtex, 'GTEx', 'BrainSpan')
        obs = pd.DataFrame({
            'age_numerical': age,
            'age_years': age,
            'dataset': dataset,
            'batch': dataset,
        })
    if 'age_numerical' not in obs:
        obs['age_numerical'] = obs['age_years']
    if 'batch' not in obs:
        obs['batch'] = obs['dataset']
    obs['age_scaled'] = age_to_scaled(obs.age_numerical)
    if 'structure_acronym' not in obs:
        standard_regions = ['MFC', 'DFC', 'HIP', 'AMY', 'STR', 'CBC', 'CB', 'V1C']
        obs['structure_acronym'] = rng.choice(standard_regions, n)
    if 'region' not in obs:
        obs['region'] = obs['structure_acronym']
    if 'sex' not in obs:
        obs['sex'] = rng.choice(['Male', 'Female'], n)
    obs['donor_id'] = [f'D{i:05d}' for i in range(n)]
    obs['sample_id'] = [f'S{i:05d}' for i in range(n)]
    obs['library_size'] = np.exp(rng.normal(np.log(4.5e7), .35, n)).astype(np.int64)
    obs = obs.sort_values('age_scaled').set_index('sample_id')
    return obs


def basis(t):
    t=np.asarray(t)
    sig=lambda c,k:1/(1+np.exp(-k*(t-c)))
    bump=lambda c,w:np.exp(-.5*((t-c)/w)**2)
    B=np.column_stack([np.ones_like(t),sig(.12,18),sig(.25,14),sig(.45,11),sig(.76,14),
                       bump(.10,.035),bump(.22,.055),bump(.48,.085),bump(.79,.075),
                       np.sin(2*np.pi*t),np.cos(2*np.pi*t),np.maximum(t-.72,0)**2])
    names=['intercept','prenatal_transition','childhood_transition','maturation_transition',
           'aging_transition','prenatal_bump','childhood_bump','midlife_bump','aging_bump',
           'sinusoid','cosinusoid','late_quadratic']
    return B, names


def gene_parameters(cfg, rng):
    fam=np.array(['stable','developmental_up','developmental_down','transient','u_shaped','aging_up','aging_down','multi_phase'])
    pr=np.array([.18,.18,.18,.14,.10,.08,.08,.06])
    family=rng.choice(fam,cfg.n_genes,p=pr)
    W=rng.normal(0,.08,(cfg.n_genes,cfg.n_basis)).astype('float32')
    W[:,0]=rng.normal(2,.7,cfg.n_genes)
    for name in fam:
        ix=np.flatnonzero(family==name)
        if name=='stable': W[ix,1:]*=.2
        elif name=='developmental_up': W[ix,1:4]+=rng.uniform(.6,1.8,(len(ix),3))
        elif name=='developmental_down': W[ix,1:4]-=rng.uniform(.6,1.8,(len(ix),3))
        elif name=='transient': W[ix,5:9]+=rng.choice([-1,1],(len(ix),4))*rng.uniform(.8,2,(len(ix),4))
        elif name=='u_shaped': W[ix,2]-=rng.uniform(.7,1.5,len(ix)); W[ix,4]+=rng.uniform(.7,1.5,len(ix))
        elif name=='aging_up': W[ix,4]+=rng.uniform(.8,1.8,len(ix)); W[ix,11]+=rng.uniform(.3,1,len(ix))
        elif name=='aging_down': W[ix,4]-=rng.uniform(.8,1.8,len(ix)); W[ix,11]-=rng.uniform(.3,1,len(ix))
        elif name=='multi_phase': W[ix,1:9]+=rng.normal(0,.9,(len(ix),8))
    gene_names = get_gene_names(cfg.n_genes)
    var = pd.DataFrame(index=gene_names)
    var['gene_symbol'] = gene_names
    var['biotype'] = 'protein_coding'
    var['trajectory_family'] = family
    var['dispersion'] = np.exp(rng.normal(np.log(cfg.dispersion_median), .45, cfg.n_genes)).astype('float32')
    var['dataset_offset'] = rng.normal(0, cfg.dataset_offset_sd, cfg.n_genes).astype('float32')
    var['dataset_scale'] = np.exp(rng.normal(0, cfg.dataset_scale_sd, cfg.n_genes)).astype('float32')
    return var, W


def make_truth(t,W,chunk=4000):
    B,_=basis(t); out=np.empty((len(t),len(W)),dtype='float32')
    for s in range(0,len(W),chunk): out[:,s:s+chunk]=(B@W[s:s+chunk].T).astype('float32')
    return out


def to_logcpm(logexpr):
    rel=np.exp(np.clip(logexpr,-8,8).astype('float64')); rel/=np.maximum(rel.sum(1,keepdims=True),1e-12)
    return np.log1p(rel*1e6).astype('float32')


def simulate(cfg,out):
    rng=np.random.default_rng(cfg.replicate); out=Path(out); out.mkdir(parents=True,exist_ok=True)
    obs=sample_design(cfg,rng); var,W=gene_parameters(cfg,rng)
    t=obs.age_scaled.to_numpy(); latent=make_truth(t,W)
    regions=pd.Categorical(obs.structure_acronym); re=rng.normal(0,cfg.region_effect_sd,(len(regions.categories),cfg.n_genes)).astype('float32')
    latent+=re[regions.codes]
    latent+=rng.normal(0,cfg.donor_effect_sd,latent.shape).astype('float32')
    truth_obs=to_logcpm(latent)
    gtex=(obs.batch.to_numpy()=='GTEx')[:,None]
    biased=latent*np.where(gtex,var.dataset_scale.to_numpy(),1.0)+gtex*var.dataset_offset.to_numpy()
    age_noise=1+cfg.heteroscedasticity*np.abs(t-.5)*2
    noisy=biased+rng.normal(0,cfg.noise_sd*age_noise[:,None],biased.shape).astype('float32')
    X=to_logcpm(noisy)
    A=ad.AnnData(X=X,obs=obs,var=var); A.layers['truth_log1p']=truth_obs; A.varm['basis_loadings']=W
    if cfg.count_layer:
        rel=np.expm1(X); rel/=np.maximum(rel.sum(1,keepdims=True),1e-12)
        mu=rel*obs.library_size.to_numpy()[:,None]; theta=var.dispersion.to_numpy()[None,:]
        counts=rng.negative_binomial(theta,theta/(theta+mu)).astype('int32')
        A.layers['counts']=sparse.csr_matrix(counts)
    geom=sampling_geometry(t); A.uns['simulation_config']=asdict(cfg); A.uns['sampling_geometry']=geom; A.uns['basis_names']=basis([0])[1]
    A.write_h5ad(out/'observations.h5ad',compression='gzip')

    gt=np.linspace(0,1,cfg.n_grid)
    age_num = scaled_to_age(gt)
    true=to_logcpm(make_truth(gt,W))
    G=ad.AnnData(X=true,obs=pd.DataFrame({'age_numerical':age_num,'age_years':age_num,'age_scaled':gt},index=[f'T{i:04d}' for i in range(cfg.n_grid)]),var=var.copy())
    G.varm['basis_loadings']=W; G.uns['simulation_config']=asdict(cfg); G.uns['sampling_geometry']=geom

    # Optional branching ground truth
    if cfg.branch_age is not None:
        b_scaled = age_to_scaled(cfg.branch_age)
        mask_b = gt >= b_scaled
        W_b1 = W.copy()
        # Accelerated aging perturbation for branch 1
        W_b1[:, 4] += rng.uniform(0.5, 1.5, cfg.n_genes).astype('float32')  # aging transition
        true_b1 = to_logcpm(make_truth(gt, W_b1))
        # Ensure smooth transition before branch_age
        true_b1[~mask_b] = true[~mask_b]
        G.layers['branch0'] = true
        G.layers['branch1'] = true_b1
        G.uns['branch_age'] = float(cfg.branch_age)
        A.uns['branch_age'] = float(cfg.branch_age)

    G.write_h5ad(out/'truth_grid.h5ad',compression='gzip')
    pd.DataFrame([{**asdict(cfg),**geom}]).to_csv(out/'manifest.csv',index=False)


def main():
    p=argparse.ArgumentParser(); p.add_argument('--output-root',type=Path,default=Path('simulated_anndata'))
    p.add_argument('--n-genes',type=int,default=20000); p.add_argument('--n-samples',type=int,default=1000); p.add_argument('--replicates',type=int,default=3)
    p.add_argument('--scenarios',nargs='+',default=['brainspan_gtex_like','uniform','early_sparse','adult_sparse','central_gap'])
    p.add_argument('--noise-sd',type=float,default=.18); p.add_argument('--confounding-strength',type=float,default=1.0)
    p.add_argument('--branch-age',type=float,default=None,help='Simulate branching bifurcation after this age in years (e.g. 45.0)')
    p.add_argument('--age-template-csv'); p.add_argument('--no-counts',action='store_true')
    a=p.parse_args()
    for sc in a.scenarios:
        for rep in range(a.replicates):
            cfg=Config(n_genes=a.n_genes,n_samples=a.n_samples,scenario=sc,replicate=rep,noise_sd=a.noise_sd,
                       confounding_strength=a.confounding_strength,branch_age=a.branch_age,age_template_csv=a.age_template_csv,count_layer=not a.no_counts)
            simulate(cfg,a.output_root/sc/f'replicate_{rep:03d}')
if __name__=='__main__': main()
