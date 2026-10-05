#!/usr/bin/env python3
"""Create intuitive benchmark figures from observation/truth AnnData files.

Prediction convention
---------------------
Add model outputs to truth_grid.h5ad as layers:
    pred__<model>   : predicted mean, shape [n_grid, n_genes]
    std__<model>    : predictive/ensemble standard deviation
    lower__<model>  : optional interval lower bound
    upper__<model>  : optional interval upper bound

Gene-level metrics CSV should contain at least:
    model, gene_id, ISE, GapISE, DISE
"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

try:
    import anndata as ad
except ImportError as e:
    raise SystemExit("Install anndata first: pip install anndata h5py") from e


def available_models(truth) -> List[str]:
    return sorted(k.split("pred__", 1)[1] for k in truth.layers.keys() if k.startswith("pred__"))


def select_genes(obs, truth, metrics: Optional[pd.DataFrame], n_each: int = 2) -> Dict[str, List[str]]:
    truth_var = np.var(np.asarray(truth.X), axis=0)
    selected = {
        "high_true_variance": truth.var_names[np.argsort(truth_var)[-n_each:][::-1]].tolist(),
        "stable_control": truth.var_names[np.argsort(truth_var)[:n_each]].tolist(),
    }
    if metrics is not None and len(metrics):
        gene_col = "gene_id" if "gene_id" in metrics.columns else "gene"
        if "GapISE" in metrics:
            best = metrics.groupby(gene_col)["GapISE"].max().sort_values(ascending=False)
            selected["high_gap_error"] = [str(x) for x in best.head(n_each).index]
        if "ISE" in metrics:
            best = metrics.groupby(gene_col)["ISE"].max().sort_values(ascending=False)
            selected["high_global_error"] = [str(x) for x in best.head(n_each).index]
    models = available_models(truth)
    if models:
        stds = []
        for model in models:
            key = f"std__{model}"
            if key in truth.layers:
                stds.append(np.asarray(truth.layers[key]))
        if stds:
            mean_std = np.mean(np.stack(stds), axis=(0, 1))
            selected["high_uncertainty"] = truth.var_names[np.argsort(mean_std)[-n_each:][::-1]].tolist()
    return selected


def plot_age_design(obs, out: Path) -> None:
    frame = obs.obs
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    dataset_col = "dataset" if "dataset" in frame.columns else ("batch" if "batch" in frame.columns else None)
    age_col = "age_years" if "age_years" in frame.columns else "age_numerical"
    if dataset_col:
        for dataset, group in frame.groupby(dataset_col, observed=True):
            axes[0].hist(group[age_col], bins=35, alpha=0.55, label=str(dataset))
            axes[1].hist(group["age_scaled"], bins=35, alpha=0.55, label=str(dataset))
    else:
        axes[0].hist(frame[age_col], bins=35, alpha=0.55)
        axes[1].hist(frame["age_scaled"], bins=35, alpha=0.55)
    axes[0].set(xlabel="Age (years; prenatal values are negative)", ylabel="Samples", title="Chronological-age design")
    axes[1].set(xlabel="Transformed age", ylabel="Samples", title="Model-time sampling density")
    for ax in axes: ax.legend(frameon=False)
    fig.tight_layout(); fig.savefig(out / "figure_01_age_design.png", dpi=180); plt.close(fig)


def plot_expression_heatmap(obs, truth, out: Path, n_genes: int = 100) -> None:
    x = np.asarray(obs.X)
    idx = np.argsort(np.var(np.asarray(truth.X), axis=0))[-n_genes:]
    order = np.argsort(obs.obs["age_scaled"].to_numpy())
    z = x[order][:, idx].T
    z = (z - z.mean(1, keepdims=True)) / np.maximum(z.std(1, keepdims=True), 1e-6)
    fig, ax = plt.subplots(figsize=(13, 7))
    im = ax.imshow(z, aspect="auto", interpolation="nearest", cmap="coolwarm", vmin=-2.5, vmax=2.5)
    ax.set(xlabel="Samples ordered by age", ylabel="Top variable genes", title="Synthetic expression landscape")
    fig.colorbar(im, ax=ax, label="Gene-wise z-score")
    fig.tight_layout(); fig.savefig(out / "figure_02_expression_landscape.png", dpi=180); plt.close(fig)


def plot_gene_gallery(obs, truth, selected: Dict[str, List[str]], out: Path) -> None:
    genes = []
    labels = []
    for category, items in selected.items():
        for gene in items:
            if gene in truth.var_names and gene not in genes:
                genes.append(gene); labels.append(category)
    if not genes: return
    models = available_models(truth)
    ncols = 2
    nrows = int(np.ceil(len(genes) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(13, 3.8 * nrows), squeeze=False)
    age_col = "age_years" if "age_years" in truth.obs.columns else "age_numerical"
    age = truth.obs[age_col].to_numpy()
    dataset_col = "dataset" if "dataset" in obs.obs.columns else ("batch" if "batch" in obs.obs.columns else None)
    for ax, gene, category in zip(axes.flat, genes, labels):
        j = truth.var_names.get_loc(gene); k = obs.var_names.get_loc(gene)
        if dataset_col:
            for dataset, group in obs.obs.groupby(dataset_col, observed=True):
                rows = obs.obs_names.get_indexer(group.index)
                ax.scatter(group[age_col], np.asarray(obs.X)[rows, k], s=11, alpha=0.45, label=f"observed: {dataset}")
        else:
            ax.scatter(obs.obs[age_col], np.asarray(obs.X)[:, k], s=11, alpha=0.45, label="observed")
        ax.plot(age, np.asarray(truth.X)[:, j], color="black", lw=2.2, label="truth")
        for model in models:
            pred = np.asarray(truth.layers[f"pred__{model}"])[:, j]
            ax.plot(age, pred, lw=1.6, label=model)
            std_key = f"std__{model}"
            if std_key in truth.layers:
                sd = np.asarray(truth.layers[std_key])[:, j]
                ax.fill_between(age, pred - 1.96 * sd, pred + 1.96 * sd, alpha=0.12)
        symbol = truth.var.iloc[j].get("gene_symbol", gene)
        ax.set(title=f"{symbol} | {category}", xlabel="Age (years)", ylabel="log1p(CPM)")
    for ax in axes.flat[len(genes):]: ax.axis("off")
    handles, legend_labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, legend_labels, loc="upper center", ncol=min(5, len(legend_labels)), frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 0.96)); fig.savefig(out / "figure_03_gene_trajectory_gallery.png", dpi=180); plt.close(fig)


def plot_error_summary(metrics: pd.DataFrame, out: Path) -> None:
    if metrics is None or metrics.empty: return
    measures = [x for x in ["ISE", "GapISE", "DISE"] if x in metrics.columns]
    fig, axes = plt.subplots(1, len(measures), figsize=(5 * len(measures), 4.3), squeeze=False)
    models = list(metrics["model"].drop_duplicates())
    for ax, measure in zip(axes.flat, measures):
        data = [metrics.loc[metrics["model"] == m, measure].dropna().to_numpy() for m in models]
        ax.boxplot(data, tick_labels=models, showfliers=False)
        ax.set_yscale("log"); ax.set(title=measure, ylabel="Error (log scale)")
        ax.tick_params(axis="x", rotation=25)
    fig.tight_layout(); fig.savefig(out / "figure_04_model_error_summary.png", dpi=180); plt.close(fig)


def plot_uncertainty_density(obs, truth, metrics: Optional[pd.DataFrame], out: Path) -> None:
    models = available_models(truth)
    if not models: return
    t = truth.obs["age_scaled"].to_numpy()
    sample_t = obs.obs["age_scaled"].to_numpy()
    distance = np.min(np.abs(t[:, None] - sample_t[None, :]), axis=1)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.3))
    for model in models:
        pred = np.asarray(truth.layers[f"pred__{model}"])
        error = np.mean(np.abs(pred - np.asarray(truth.X)), axis=1)
        axes[0].plot(distance, error, ".", ms=3, alpha=0.35, label=model)
        key = f"std__{model}"
        if key in truth.layers:
            unc = np.mean(np.asarray(truth.layers[key]), axis=1)
            axes[1].plot(distance, unc, ".", ms=3, alpha=0.35, label=model)
    axes[0].set(xlabel="Distance to nearest observed age", ylabel="Mean absolute error", title="Error vs sampling sparsity")
    axes[1].set(xlabel="Distance to nearest observed age", ylabel="Mean predictive SD", title="Uncertainty vs sampling sparsity")
    for ax in axes: ax.legend(frameon=False)
    fig.tight_layout(); fig.savefig(out / "figure_05_error_uncertainty_vs_density.png", dpi=180); plt.close(fig)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--observations", type=Path, required=True)
    p.add_argument("--truth-grid", type=Path, required=True)
    p.add_argument("--metrics", type=Path, default=None)
    p.add_argument("--output", type=Path, default=Path("figures"))
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    obs = ad.read_h5ad(args.observations)
    truth = ad.read_h5ad(args.truth_grid)
    metrics = pd.read_csv(args.metrics) if args.metrics and args.metrics.exists() else None
    selected = select_genes(obs, truth, metrics)
    pd.DataFrame([(k, g) for k, gs in selected.items() for g in gs], columns=["selection_reason", "gene_id"]).to_csv(args.output / "selected_genes.csv", index=False)
    plot_age_design(obs, args.output)
    plot_expression_heatmap(obs, truth, args.output)
    plot_gene_gallery(obs, truth, selected, args.output)
    plot_error_summary(metrics, args.output)
    plot_uncertainty_density(obs, truth, metrics, args.output)


if __name__ == "__main__":
    main()
