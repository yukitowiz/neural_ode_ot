from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import torch
from torchdiffeq import odeint

from pipeline.config import Config
from pipeline.core import load_data, train_autoencoder, train_node, build_ot_trajectory_highres
from pipeline.analysis import compute_all_metrics
from pipeline.analysis.sindy import sindy_grid_search
from pipeline.utils import Logger
from pipeline.visualization import (
    plot_umap_gene_trajectories,
    plot_umap_gene_trajectories_tier3_stratified,
    plot_pca_trajectory_with_arrows,
    plot_umap_trajectory_with_arrows,
    plot_kinematic_ablation_umap,
    plot_expression_heatmap,
    plot_phase_portrait,
    plot_selected_genes_lineplot,
    save_marker_plots,
)


def _sample_node_predictions(
    node_vf,
    z0: torch.Tensor,
    t_continuous: torch.Tensor,
    n_samples: int = 30,
    device: str = "cpu",
) -> torch.Tensor:
    """MC-Dropout sampling. Returns [n_samples, T, cells, zdim]."""
    node_vf.train()  # enable dropout
    preds = []
    with torch.no_grad():
        for _ in range(n_samples):
            z0_noisy = z0 + torch.randn_like(z0) * 0.1
            pred_z = odeint(node_vf, z0_noisy.to(device), t_continuous.to(device), method="rk4")
            preds.append(pred_z.cpu().unsqueeze(0))
    return torch.cat(preds, dim=0)  # [n_samples, T, cells, zdim]


class NeuralODEPipeline:
    def __init__(self, cfg: Config):
        self.cfg = cfg
        Path(cfg.output_dir).mkdir(parents=True, exist_ok=True)
        self.logger = Logger(cfg.output_dir, cfg.verbose)

    def run(self) -> dict:
        out_dir = self.cfg.output_dir

        # ------------------------------------------------------------------
        # 1. Data
        # ------------------------------------------------------------------
        self.logger.info("Loading data")
        adata_train, adata_test, x_train, t_train, x_test, t_test = load_data(self.cfg.data)

        # ------------------------------------------------------------------
        # 2. Autoencoder
        # ------------------------------------------------------------------
        self.logger.info("Training autoencoder")
        ae_model, z_train = train_autoencoder(x_train, t_train, self.cfg.ae, self.cfg.device)

        # ------------------------------------------------------------------
        # 3. OT trajectory
        # ------------------------------------------------------------------
        self.logger.info("Building OT trajectory")
        ot_trajs, t_binned = build_ot_trajectory_highres(
            z_train,
            t_train,
            num_bins=self.cfg.ot.num_bins,
            reg_start=self.cfg.ot.reg_start,
            reg_end=self.cfg.ot.reg_end,
            normalize_cells=self.cfg.ot.normalize_cells,
            smooth=self.cfg.ot.smooth,
        )

        # ------------------------------------------------------------------
        # 4. Neural ODE
        # ------------------------------------------------------------------
        self.logger.info("Training NODE")
        node_model = train_node(ot_trajs[0], t_binned, ot_trajs, self.cfg.node, self.cfg.device)

        # ------------------------------------------------------------------
        # 5. MC-Dropout inference -> expression space
        # ------------------------------------------------------------------
        self.logger.info("Running MC-Dropout inference")
        t_continuous = torch.linspace(t_train.min().item(), t_train.max().item(), steps=50)
        pred_z_samples = _sample_node_predictions(
            node_model, ot_trajs[0], t_continuous, n_samples=30, device=self.cfg.device
        )

        self.logger.info("Decoding to expression space")
        ae_model.eval()
        with torch.no_grad():
            n_samp, T, n_cells, zdim = pred_z_samples.shape
            pred_x_list = []
            for s in range(n_samp):
                decoded = ae_model.decode(pred_z_samples[s].to(self.cfg.device)).cpu()
                pred_x_list.append(decoded.unsqueeze(0))
            pred_x_samples = torch.cat(pred_x_list, dim=0)  # [n_samples, T, cells, genes]

        mean_pred_x = pred_x_samples.mean(dim=(0, 2)).numpy()   # [T, genes]
        std_pred_x = pred_x_samples.std(dim=(0, 2)).numpy()     # [T, genes]
        pred_x_node = pred_x_samples.mean(dim=0).numpy()        # [T, cells, genes]

        # ------------------------------------------------------------------
        # 6. Metrics
        # ------------------------------------------------------------------
        self.logger.info("Evaluating metrics")
        metrics = compute_all_metrics(pred_x_node, x_test.numpy())
        self.logger.info(
            f"EMD: {metrics['emd']:.6f} | "
            f"Smoothness: {metrics['smoothness']:.6f} | "
            f"Continuity: {metrics['continuity']:.6e}"
        )

        # ------------------------------------------------------------------
        # 7. Visualizations
        # ------------------------------------------------------------------
        self.logger.info("Generating visualizations")

        # UMAP Tier 1
        try:
            cluster_labels = plot_umap_gene_trajectories(pred_x_node, adata_train, out_dir)
            self.logger.info("Saved umap_gene_clusters_tier1.png")
        except Exception as e:
            self.logger.warning(f"plot_umap_gene_trajectories failed: {e}")
            cluster_labels = None

        # UMAP Tier 3-2
        try:
            plot_umap_gene_trajectories_tier3_stratified(pred_x_node, adata_train, out_dir)
            self.logger.info("Saved umap_gene_clusters_tier3_stratified.png")
        except Exception as e:
            self.logger.warning(f"plot_umap_gene_trajectories_tier3_stratified failed: {e}")

        # PCA + arrows
        try:
            plot_pca_trajectory_with_arrows(pred_x_node, out_dir)
            self.logger.info("Saved pca_trajectory_with_arrows.png")
        except Exception as e:
            self.logger.warning(f"plot_pca_trajectory_with_arrows failed: {e}")

        # UMAP + arrows
        try:
            plot_umap_trajectory_with_arrows(pred_x_node, out_dir)
            self.logger.info("Saved umap_trajectory_with_arrows.png")
        except Exception as e:
            self.logger.warning(f"plot_umap_trajectory_with_arrows failed: {e}")

        # Kinematic ablation
        try:
            plot_kinematic_ablation_umap(pred_x_node, adata_train, out_dir)
            self.logger.info("Saved kinematic ablation UMAPs")
        except Exception as e:
            self.logger.warning(f"plot_kinematic_ablation_umap failed: {e}")

        # Expression heatmap
        try:
            plot_expression_heatmap(pred_x_node, adata_train, out_dir, n_genes_show=50)
            self.logger.info("Saved expression_heatmap.png")
        except Exception as e:
            self.logger.warning(f"plot_expression_heatmap failed: {e}")

        # Phase portrait
        try:
            plot_phase_portrait(pred_x_node, out_dir)
            self.logger.info("Saved phase_portrait.png")
        except Exception as e:
            self.logger.warning(f"plot_phase_portrait failed: {e}")

        # Selected genes lineplot
        try:
            plot_selected_genes_lineplot(pred_x_node, adata_train, out_dir)
            self.logger.info("Saved selected_genes_lineplot.png")
        except Exception as e:
            self.logger.warning(f"plot_selected_genes_lineplot failed: {e}")

        # Marker plots
        try:
            from target_gene_sets import iter_target_genes_within_data, flatten_target_genes
            available_markers = [gene for _, gene, _ in iter_target_genes_within_data(adata_train.var_names)]
            if not available_markers:
                available_markers = flatten_target_genes()
            if not available_markers:
                available_markers = list(adata_train.var_names[:3])
            save_marker_plots(
                available_markers, adata_train,
                mean_pred_x, std_pred_x,
                t_continuous.numpy(), cluster_labels,
                x_train, t_train, x_test, t_test,
                out_dir,
                test_age_min=self.cfg.data.test_age_min,
                test_age_max=self.cfg.data.test_age_max,
            )
            self.logger.info(f"Saved marker plots for: {', '.join(available_markers)}")
        except Exception as e:
            self.logger.warning(f"save_marker_plots failed: {e}")

        # ------------------------------------------------------------------
        # 8. SINDy grid search
        # ------------------------------------------------------------------
        self.logger.info("Running SINDy grid search")
        sindy_diag: dict | None = None
        try:
            selected_traj = mean_pred_x  # [T, genes]
            tvals = t_continuous.numpy()
            sindy_model, sindy_meta = sindy_grid_search(
                selected_traj,
                thresholds=self.cfg.sindy.thresholds_grid,
            )
            sindy_diag = sindy_meta
            if sindy_model is not None:
                import pickle
                model_path = os.path.join(out_dir, "sindy_best_model.pkl")
                with open(model_path, "wb") as fh:
                    pickle.dump(sindy_model, fh)
                self.logger.info(f"SINDy best model saved to {model_path}")
                cfg_path = os.path.join(out_dir, "sindy_best_cfg.json")
                with open(cfg_path, "w", encoding="utf-8") as fh:
                    json.dump(sindy_meta, fh, indent=2, default=str)
        except Exception as e:
            self.logger.warning(f"SINDy failed: {e}")

        # ------------------------------------------------------------------
        # 9. Causal analysis
        # ------------------------------------------------------------------
        self.logger.info("Running causal (Granger) analysis")
        try:
            from pipeline.analysis.causal import granger_causality_matrix
            gene_count = min(10, mean_pred_x.shape[1])
            g_mat = granger_causality_matrix(mean_pred_x[:, :gene_count], maxlag=2)
            np.savetxt(os.path.join(out_dir, "granger_pvalue_matrix.csv"), g_mat, delimiter=",")
            self.logger.info("Saved granger_pvalue_matrix.csv")
        except Exception as e:
            self.logger.warning(f"Granger causality failed: {e}")

        # ------------------------------------------------------------------
        # 10. summary.txt
        # ------------------------------------------------------------------
        try:
            from target_gene_sets import summary_header_lines
            summary_lines = summary_header_lines()
        except Exception:
            summary_lines = []

        summary_lines += [
            f"EMD (Neural ODE): {metrics['emd']:.6f}",
            f"Smoothness: {metrics['smoothness']:.6f}",
            f"Manifold Continuity: {metrics['continuity']:.6e}",
            "",
            "SINDy diagnostics:",
        ]
        if sindy_diag:
            try:
                summary_lines.append(json.dumps(sindy_diag, indent=2, default=str))
            except Exception:
                summary_lines.append(str(sindy_diag))
        else:
            summary_lines.append("No SINDy diagnostics collected.")

        summary_path = os.path.join(out_dir, "summary.txt")
        with open(summary_path, "w", encoding="utf-8") as fh:
            fh.write("\n".join(summary_lines) + "\n")
        self.logger.info(f"Saved summary at: {summary_path}")

        self.logger.info("All done.")

        return {
            "metrics": metrics,
            "autoencoder": ae_model,
            "node": node_model,
            "adata_train": adata_train,
            "adata_test": adata_test,
            "mean_pred_x": mean_pred_x,
            "std_pred_x": std_pred_x,
            "pred_x_node": pred_x_node,
            "cluster_labels": cluster_labels,
        }
