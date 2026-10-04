import os
import tempfile
import numpy as np
import pytest
from pipeline.visualization.training_curves import plot_training_loss_curves
from pipeline.visualization.metrics_summary import (
    plot_trajectory_dynamics_quality,
    plot_benchmark_radar_chart,
)
from pipeline.visualization.markers import plot_bifurcated_genes_grid


def test_plot_training_loss_curves_branched():
    with tempfile.TemporaryDirectory() as tmp_dir:
        ae_history = {
            "pretrain_loss": [1.0, 0.8, 0.6],
            "finetune_recon": [0.5, 0.4, 0.3],
            "finetune_cov": [0.1, 0.08, 0.05],
            "finetune_total": [0.6, 0.48, 0.35],
        }
        vf_history = {
            "loss": [0.2, 0.15, 0.1],
            "branch0_loss": [0.18, 0.13, 0.09],
            "branch1_loss": [0.22, 0.17, 0.11],
            "branch_age_history": [45.0, 44.5, 43.8],
        }

        out_path = plot_training_loss_curves(ae_history, vf_history, tmp_dir)
        assert out_path is not None
        assert os.path.exists(out_path)
        assert os.path.getsize(out_path) > 1000


def test_plot_training_loss_curves_single():
    with tempfile.TemporaryDirectory() as tmp_dir:
        ae_history = {"finetune_total": [0.5, 0.3]}
        vf_history = {"loss": [0.1, 0.05]}

        out_path = plot_training_loss_curves(ae_history, vf_history, tmp_dir)
        assert out_path is not None
        assert os.path.exists(out_path)


def test_plot_trajectory_dynamics_quality():
    with tempfile.TemporaryDirectory() as tmp_dir:
        metrics = {
            "emd": 0.045,
            "smoothness": 0.012,
            "continuity": 0.003,
            "local_continuity": 0.85,
            "mse": 0.08,
            "r2_mean": 0.72,
            "r2_median": 0.75,
        }
        T = 20
        N = 10
        G = 5
        pred_traj = np.random.randn(T, N, G)
        t_continuous = np.linspace(20, 80, T)

        out_path = plot_trajectory_dynamics_quality(
            metrics, pred_traj, t_continuous, tmp_dir
        )
        assert os.path.exists(out_path)
        assert os.path.getsize(out_path) > 1000


def test_plot_benchmark_radar_chart():
    with tempfile.TemporaryDirectory() as tmp_dir:
        results = {
            "Legacy RK4": {
                "emd": 0.08,
                "smoothness": 0.025,
                "local_continuity": 0.65,
                "r2_mean": 0.60,
                "mse": 0.12,
            },
            "OT-FM Base": {
                "emd": 0.045,
                "smoothness": 0.012,
                "local_continuity": 0.82,
                "r2_mean": 0.74,
                "mse": 0.07,
            },
            "Branched Mixture": {
                "emd": 0.038,
                "smoothness": 0.010,
                "local_continuity": 0.86,
                "r2_mean": 0.78,
                "mse": 0.06,
            },
            "Branched SB": {
                "emd": 0.032,
                "smoothness": 0.009,
                "local_continuity": 0.89,
                "r2_mean": 0.81,
                "mse": 0.05,
            },
        }
        out_path = plot_benchmark_radar_chart(results, tmp_dir)
        assert os.path.exists(out_path)
        assert os.path.getsize(out_path) > 1000


def test_plot_bifurcated_genes_grid():
    import anndata as ad
    import pandas as pd

    with tempfile.TemporaryDirectory() as tmp_dir:
        t_vals = np.linspace(20, 80, 50)
        genes = ["APOE", "BDNF", "MAPT", "APP", "TREM2", "GFAP"]
        adata = ad.AnnData(
            X=np.zeros((10, len(genes))),
            var=pd.DataFrame(index=genes),
        )
        mean_b0 = np.random.randn(len(t_vals), len(genes))
        mean_b1 = np.random.randn(len(t_vals), len(genes))
        gene_indices = [0, 1, 2, 3, 4, 5]

        plot_bifurcated_genes_grid(
            adata_train=adata,
            mean_pred_x_b0=mean_b0,
            mean_pred_x_b1=mean_b1,
            t_vals=t_vals,
            out_dir=tmp_dir,
            gene_indices=gene_indices,
            branch_age=45.0,
        )
        out_path = os.path.join(tmp_dir, "bifurcated_genes_trajectory_grid.png")
        assert os.path.exists(out_path)
        assert os.path.getsize(out_path) > 1000
