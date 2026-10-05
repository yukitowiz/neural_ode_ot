#!/usr/bin/env python3
"""Generate scalable lifelong brain-transcriptome simulations in AnnData format.

Outputs per scenario/replicate
------------------------------
observations.h5ad : samples x genes
    X                         log1p(CPM)-like observed expression
    layers['counts']          sparse negative-binomial counts
    layers['truth_log1p']     noise-free expression at observed ages
    obs                       age, dataset, donor, region, library size, etc.
    var                       synthetic gene metadata
    varm['basis_loadings']    low-rank trajectory loadings

truth_grid.h5ad : dense age grid x genes
    X                         ground-truth log-expression trajectories
    obs                       dense age grid metadata
    var                       same genes as observations.h5ad

The default is 20,000 synthetic protein-coding genes. The generator is low-rank,
so biologically diverse trajectories can be produced without constructing a
separate expensive model for every gene.
"""
from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd
from scipy import sparse

try:
    import anndata as ad
except ImportError as e:
    raise SystemExit("Install anndata first: pip install anndata h5py") from e


@dataclass
class Config:
    n_genes: int = 20_000
    n_samples: int = 1_000
    n_basis: int = 12
    n_grid: int = 401
    n_regions: int = 4
    scenario: str = "brainspan_gtex_like"
    noise_scale: float = 0.22
    dispersion_median: float = 18.0
    dataset_offset_sd: float = 0.18
    dataset_scale_sd: float = 0.06
    seed: int = 0
    age_template_csv: Optional[str] = None


def age_to_scaled(age_years: np.ndarray) -> np.ndarray:
    """Map -0.75 to 90 years to [0, 1] with extra resolution around birth."""
    conception_years = np.maximum(age_years + 0.75, 1.0 / 365.25)
    z = np.log2(conception_years * 365.25 / 7.0)
    lo = np.log2(1.0)
    hi = np.log2((90.75 * 365.25) / 7.0)
    return np.clip((z - lo) / (hi - lo), 0.0, 1.0)


def scaled_to_age(t: np.ndarray) -> np.ndarray:
    lo = np.log2(1.0)
    hi = np.log2((90.75 * 365.25) / 7.0)
    days = 7.0 * np.power(2.0, lo + t * (hi - lo))
    return days / 365.25 - 0.75


def sample_age_design(cfg: Config, rng: np.random.Generator) -> pd.DataFrame:
    if cfg.age_template_csv:
        frame = pd.read_csv(cfg.age_template_csv)
        required = {"age_years", "dataset"}
        missing = required - set(frame.columns)
        if missing:
            raise ValueError(f"Age template is missing columns: {sorted(missing)}")
        idx = rng.choice(len(frame), cfg.n_samples, replace=len(frame) < cfg.n_samples)
        obs = frame.iloc[idx].reset_index(drop=True).copy()
    else:
        n = cfg.n_samples
        if cfg.scenario == "uniform":
            age = rng.uniform(-0.65, 90.0, n)
            dataset = np.where(age < 25, "BrainSpan_like", "GTEx_like")
        elif cfg.scenario == "early_sparse":
            n_early = int(0.20 * n)
            early = -0.65 + rng.beta(1.3, 2.8, n_early) * 25.65
            adult = 20 + rng.beta(2.2, 1.8, n - n_early) * 70
            age = np.r_[early, adult]
            dataset = np.r_[np.repeat("BrainSpan_like", n_early), np.repeat("GTEx_like", n - n_early)]
        elif cfg.scenario == "adult_sparse":
            n_early = int(0.75 * n)
            early = -0.65 + rng.beta(0.8, 2.0, n_early) * 30.65
            adult = 25 + rng.beta(1.6, 2.5, n - n_early) * 65
            age = np.r_[early, adult]
            dataset = np.r_[np.repeat("BrainSpan_like", n_early), np.repeat("GTEx_like", n - n_early)]
        elif cfg.scenario == "central_gap":
            n_left = int(0.38 * n)
            age = np.r_[rng.uniform(-0.65, 12, n_left), rng.uniform(35, 90, n - n_left)]
            dataset = np.r_[np.repeat("BrainSpan_like", n_left), np.repeat("GTEx_like", n - n_left)]
        elif cfg.scenario == "brainspan_gtex_like":
            n_bs = int(0.34 * n)
            # Dense prenatal/early development, few later BrainSpan-like donors.
            prenatal = -0.65 + rng.beta(1.4, 1.8, int(0.42 * n_bs)) * 0.65
            child = rng.beta(0.65, 2.3, int(0.38 * n_bs)) * 18
            young = 12 + rng.beta(1.2, 2.5, n_bs - len(prenatal) - len(child)) * 28
            gtex = 20 + rng.beta(2.0, 1.5, n - n_bs) * 70
            age = np.r_[prenatal, child, young, gtex]
            dataset = np.r_[np.repeat("BrainSpan_like", n_bs), np.repeat("GTEx_like", n - n_bs)]
        else:
            raise ValueError(f"Unknown scenario: {cfg.scenario}")
        obs = pd.DataFrame({"age_years": age, "dataset": dataset})

    order = np.argsort(obs["age_years"].to_numpy())
    obs = obs.iloc[order].reset_index(drop=True)
    obs["age_scaled"] = age_to_scaled(obs["age_years"].to_numpy())
    obs["sample_id"] = [f"S{i:05d}" for i in range(len(obs))]
    obs["donor_id"] = [f"D{i:05d}" for i in range(len(obs))]
    obs["region"] = rng.choice(["cortex", "frontal_cortex", "hippocampus", "cerebellum"], len(obs))
    obs["sex"] = rng.choice(["F", "M"], len(obs))
    obs["library_size"] = np.exp(rng.normal(np.log(45_000_000), 0.35, len(obs))).astype(np.int64)
    obs.index = obs["sample_id"].astype(str)
    return obs


def make_basis(t: np.ndarray) -> Tuple[np.ndarray, list[str]]:
    """Shared developmental/aging basis functions."""
    def sig(c, k): return 1.0 / (1.0 + np.exp(-k * (t - c)))
    def bump(c, w): return np.exp(-0.5 * ((t - c) / w) ** 2)
    basis = np.column_stack([
        np.ones_like(t),
        sig(0.12, 18), sig(0.25, 14), sig(0.45, 11), sig(0.76, 14),
        bump(0.10, 0.035), bump(0.22, 0.055), bump(0.48, 0.085), bump(0.79, 0.075),
        np.sin(2 * np.pi * t), np.cos(2 * np.pi * t),
        np.maximum(t - 0.72, 0) ** 2,
    ])
    names = ["intercept", "prenatal_transition", "childhood_transition", "maturation_transition",
             "aging_transition", "prenatal_bump", "childhood_bump", "midlife_bump", "aging_bump",
             "sinusoid", "cosinusoid", "late_quadratic"]
    return basis, names


def generate_gene_parameters(cfg: Config, rng: np.random.Generator) -> Tuple[pd.DataFrame, np.ndarray]:
    g = cfg.n_genes
    families = np.array(["stable", "developmental_up", "developmental_down", "transient",
                         "u_shaped", "aging_up", "aging_down", "multi_phase"])
    probs = np.array([0.18, 0.18, 0.18, 0.14, 0.10, 0.08, 0.08, 0.06])
    family = rng.choice(families, g, p=probs)
    loadings = rng.normal(0, 0.08, (g, cfg.n_basis)).astype(np.float32)
    loadings[:, 0] = rng.normal(2.0, 0.7, g)

    for name in families:
        idx = np.flatnonzero(family == name)
        if name == "stable":
            loadings[idx, 1:] *= 0.20
        elif name == "developmental_up":
            loadings[idx, 1:4] += rng.uniform(0.6, 1.8, (len(idx), 3))
        elif name == "developmental_down":
            loadings[idx, 1:4] -= rng.uniform(0.6, 1.8, (len(idx), 3))
        elif name == "transient":
            loadings[idx, 5:9] += rng.choice([-1, 1], (len(idx), 4)) * rng.uniform(0.8, 2.0, (len(idx), 4))
        elif name == "u_shaped":
            loadings[idx, 2] -= rng.uniform(0.7, 1.5, len(idx)); loadings[idx, 4] += rng.uniform(0.7, 1.5, len(idx))
        elif name == "aging_up":
            loadings[idx, 4] += rng.uniform(0.8, 1.8, len(idx)); loadings[idx, 11] += rng.uniform(0.3, 1.0, len(idx))
        elif name == "aging_down":
            loadings[idx, 4] -= rng.uniform(0.8, 1.8, len(idx)); loadings[idx, 11] -= rng.uniform(0.3, 1.0, len(idx))
        elif name == "multi_phase":
            loadings[idx, 1:9] += rng.normal(0, 0.9, (len(idx), 8))

    var = pd.DataFrame(index=[f"ENSGSIM{i:011d}" for i in range(g)])
    var["gene_symbol"] = [f"SIMGENE{i:05d}" for i in range(g)]
    var["biotype"] = "protein_coding"
    var["trajectory_family"] = family
    var["dispersion"] = np.exp(rng.normal(np.log(cfg.dispersion_median), 0.45, g)).astype(np.float32)
    var["dataset_offset"] = rng.normal(0, cfg.dataset_offset_sd, g).astype(np.float32)
    var["dataset_scale"] = np.exp(rng.normal(0, cfg.dataset_scale_sd, g)).astype(np.float32)
    return var, loadings


def expression_from_basis(t: np.ndarray, loadings: np.ndarray, chunk: int = 2_000) -> np.ndarray:
    basis, _ = make_basis(t)
    result = np.empty((len(t), loadings.shape[0]), dtype=np.float32)
    for start in range(0, loadings.shape[0], chunk):
        stop = min(start + chunk, loadings.shape[0])
        x = basis @ loadings[start:stop].T
        result[:, start:stop] = x.astype(np.float32)
    return result


def simulate(cfg: Config, out_dir: Path) -> None:
    rng = np.random.default_rng(cfg.seed)
    out_dir.mkdir(parents=True, exist_ok=True)
    obs = sample_age_design(cfg, rng)
    var, loadings = generate_gene_parameters(cfg, rng)

    truth_sample = expression_from_basis(obs["age_scaled"].to_numpy(), loadings)
    region_effect = rng.normal(0, 0.10, (cfg.n_regions, cfg.n_genes)).astype(np.float32)
    region_codes = pd.Categorical(obs["region"]).codes
    truth_sample += region_effect[region_codes]

    is_gtex = (obs["dataset"].to_numpy() == "GTEx_like")[:, None]
    latent_log_mu = truth_sample * np.where(is_gtex, var["dataset_scale"].to_numpy(), 1.0)
    latent_log_mu += is_gtex * var["dataset_offset"].to_numpy()
    latent_log_mu += rng.normal(0, cfg.noise_scale, latent_log_mu.shape).astype(np.float32)

    # Convert latent expression to count means with sample-specific library sizes.
    relative = np.exp(np.clip(latent_log_mu, -8, 8)).astype(np.float64)
    relative /= np.maximum(relative.sum(axis=1, keepdims=True), 1e-12)
    mu = relative * obs["library_size"].to_numpy()[:, None]
    theta = var["dispersion"].to_numpy()[None, :]
    p = theta / (theta + mu)
    counts = rng.negative_binomial(theta, p).astype(np.int32)
    cpm = counts / np.maximum(counts.sum(axis=1, keepdims=True), 1) * 1e6
    x = np.log1p(cpm).astype(np.float32)

    # Noise-free log1p(CPM) truth at observed ages.
    rel_truth = np.exp(np.clip(truth_sample, -8, 8)).astype(np.float64)
    rel_truth /= np.maximum(rel_truth.sum(axis=1, keepdims=True), 1e-12)
    truth_log1p = np.log1p(rel_truth * 1e6).astype(np.float32)

    adata = ad.AnnData(X=x, obs=obs, var=var)
    adata.layers["counts"] = sparse.csr_matrix(counts)
    adata.layers["truth_log1p"] = truth_log1p
    adata.varm["basis_loadings"] = loadings
    adata.uns["simulation_config"] = asdict(cfg)
    adata.uns["basis_names"] = make_basis(np.array([0.0]))[1]
    adata.write_h5ad(out_dir / "observations.h5ad", compression="gzip")

    grid_t = np.linspace(0, 1, cfg.n_grid)
    grid_age = scaled_to_age(grid_t)
    truth_grid = expression_from_basis(grid_t, loadings)
    rel_grid = np.exp(np.clip(truth_grid, -8, 8)).astype(np.float64)
    rel_grid /= np.maximum(rel_grid.sum(axis=1, keepdims=True), 1e-12)
    truth_grid_log1p = np.log1p(rel_grid * 1e6).astype(np.float32)
    grid_obs = pd.DataFrame({"age_scaled": grid_t, "age_years": grid_age},
                            index=[f"T{i:04d}" for i in range(cfg.n_grid)])
    truth = ad.AnnData(X=truth_grid_log1p, obs=grid_obs, var=var.copy())
    truth.varm["basis_loadings"] = loadings
    truth.uns["simulation_config"] = asdict(cfg)
    truth.write_h5ad(out_dir / "truth_grid.h5ad", compression="gzip")

    pd.DataFrame({
        "scenario": [cfg.scenario], "replicate": [cfg.seed],
        "n_samples": [cfg.n_samples], "n_genes": [cfg.n_genes],
    }).to_csv(out_dir / "manifest.csv", index=False)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--output-root", type=Path, default=Path("simulated_anndata"))
    p.add_argument("--n-genes", type=int, default=20_000)
    p.add_argument("--n-samples", type=int, default=1_000)
    p.add_argument("--replicates", type=int, default=3)
    p.add_argument("--scenarios", nargs="+", default=["brainspan_gtex_like", "uniform", "early_sparse", "adult_sparse", "central_gap"])
    p.add_argument("--age-template-csv", default=None,
                   help="Optional CSV with age_years,dataset and optionally region/sex columns.")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    for scenario in args.scenarios:
        for rep in range(args.replicates):
            cfg = Config(n_genes=args.n_genes, n_samples=args.n_samples,
                         scenario=scenario, seed=rep, age_template_csv=args.age_template_csv)
            out = args.output_root / scenario / f"replicate_{rep:03d}"
            print(f"Generating {out}")
            simulate(cfg, out)


if __name__ == "__main__":
    main()
