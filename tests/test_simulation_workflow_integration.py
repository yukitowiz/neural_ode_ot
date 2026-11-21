from pathlib import Path
import anndata as ad
import numpy as np
import pandas as pd
import pytest

from pipeline.analysis.theoretical_metrics import evaluate_theoretical_metrics
from pipeline.config import Config, DataConfig, StagesConfig


def test_config_ground_truth_path_support():
    cfg = Config()
    assert hasattr(cfg.data, "ground_truth_grid_path")
    assert cfg.data.ground_truth_grid_path is None
    assert hasattr(cfg.stages, "evaluate_theoretical_metrics")
    assert cfg.stages.evaluate_theoretical_metrics is True


def test_simulation_data_matches_real_schema_and_loads():
    # Verify that simulated AnnData has the same key columns as real data
    obs_path = Path("benchmark/lifelong_wfr_minimax_code/simulated_anndata/brainspan_gtex_like/replicate_000/observations.h5ad")
    truth_path = Path("benchmark/lifelong_wfr_minimax_code/simulated_anndata/brainspan_gtex_like/replicate_000/truth_grid.h5ad")

    assert obs_path.exists()
    assert truth_path.exists()

    obs_ad = ad.read_h5ad(obs_path)
    truth_ad = ad.read_h5ad(truth_path)

    # Required real-data schema columns
    assert "age_numerical" in obs_ad.obs.columns
    assert "structure_acronym" in obs_ad.obs.columns
    assert "batch" in obs_ad.obs.columns
    assert "sex" in obs_ad.obs.columns

    # Protein coding real gene names
    assert obs_ad.var_names[0] in {"BDNF", "ARC", "FOS", "EGR1", "NTRK2"}
    assert truth_ad.var_names[0] == obs_ad.var_names[0]

    # Evaluate theoretical metrics between a dummy prediction and truth_ad
    t_grid = truth_ad.obs["age_scaled"].to_numpy(dtype=float) if "age_scaled" in truth_ad.obs.columns else np.linspace(0, 1, len(truth_ad))
    obs_t = obs_ad.obs["age_scaled"].to_numpy(dtype=float) if "age_scaled" in obs_ad.obs.columns else np.linspace(0, 1, len(obs_ad))

    # Subset to 20 genes
    sub_truth = np.asarray(truth_ad.X[:, :20])
    sub_pred = sub_truth + 0.05
    sub_std = np.ones_like(sub_pred) * 0.1
    gene_names = list(truth_ad.var_names[:20])

    gene_df, summary = evaluate_theoretical_metrics(
        pred=sub_pred,
        truth=sub_truth,
        t=t_grid,
        observed_t=obs_t,
        std=sub_std,
        gene_names=gene_names,
        model_name="neural_ode_test",
    )

    assert len(gene_df) == 20
    assert "ISE" in gene_df.columns
    assert "GapISE" in gene_df.columns
    assert "DISE" in gene_df.columns
    assert "coverage" in gene_df.columns
    assert "gene_symbol" in gene_df.columns
    assert gene_df["gene_symbol"].iloc[0] == gene_names[0]
    assert "median_ISE" in summary
    assert "geom_fill_distance" in summary
    assert summary["median_ISE"] > 0.0


def test_build_inference_time_grid_covers_heldout_future_ages():
    import torch
    from pipeline.workflow import _build_inference_time_grid

    t_train = torch.tensor([-0.5, 10.0, 30.0, 64.5], dtype=torch.float32)
    t_test = torch.tensor([65.0, 70.0, 74.5], dtype=torch.float32)
    t_cont = _build_inference_time_grid(t_train, t_test, steps=101)

    assert len(t_cont) == 101
    assert np.isclose(float(t_cont.min().item()), -0.5, atol=1e-6)
    assert np.isclose(float(t_cont.max().item()), 74.5, atol=1e-6)
    assert float(t_cont.max().item()) > float(t_train.max().item())

    # Empty or None t_test falls back to train range
    t_cont_no_test = _build_inference_time_grid(t_train, torch.tensor([]), steps=50)
    assert np.isclose(float(t_cont_no_test.max().item()), 64.5, atol=1e-6)


def test_workflow_extrapolation_and_truth_scale_alignment_integration(tmp_path):
    import json
    import torch
    from pipeline.core.models import BranchedVectorFieldNet
    from pipeline.workflow import NeuralODEPipeline

    rng = np.random.default_rng(123)
    n_obs, n_genes, n_grid = 80, 12, 50
    ages_obs = np.concatenate([
        np.linspace(-0.5, 64.5, 65),
        np.linspace(65.5, 74.5, 15),
    ])
    ages_grid = np.linspace(-0.5, 74.5, n_grid)
    genes = ["BDNF", "ARC", "FOS"] + [f"G_{i}" for i in range(n_genes - 3)]

    offsets = np.linspace(1.8, 3.5, n_genes)[None, :]
    amps = np.linspace(0.5, 1.5, n_genes)[None, :]
    truth_b0_raw = offsets + amps * np.sin(0.05 * ages_grid[:, None])
    truth_b1_raw = offsets + amps * np.cos(0.05 * ages_grid[:, None])
    truth_raw = 0.5 * (truth_b0_raw + truth_b1_raw)
    obs_raw = offsets + amps * np.sin(0.05 * ages_obs[:, None]) + rng.normal(0, 0.15, (n_obs, n_genes))

    obs_meta = pd.DataFrame({
        "age_numerical": ages_obs,
        "structure_acronym": ["DFC"] * n_obs,
        "batch": ["BrainSpan" if a < 20 else "GTEx" for a in ages_obs],
        "sex": ["Male"] * n_obs,
        "donor_id": [f"donor_{i}" for i in range(n_obs)],
    }, index=[f"sample_{i}" for i in range(n_obs)])

    raw_path = tmp_path / "observations.h5ad"
    ad.AnnData(X=obs_raw.astype(np.float32), obs=obs_meta, var=pd.DataFrame(index=genes)).write(raw_path)

    # Pre-filtered globally Z-scored h5ad matching Config.DataConfig.h5ad_path
    filt_path = tmp_path / "observations_filtered_combat_regional_cov_age_numerical.h5ad"
    mu_all = obs_raw.mean(axis=0, keepdims=True)
    sd_all = obs_raw.std(axis=0, ddof=1, keepdims=True)
    obs_z = (obs_raw - mu_all) / sd_all
    ad.AnnData(X=obs_z.astype(np.float32), obs=obs_meta, var=pd.DataFrame(index=genes)).write(filt_path)

    truth_path = tmp_path / "truth_grid.h5ad"
    ad.AnnData(X=truth_raw.astype(np.float32), obs=pd.DataFrame({"age_numerical": ages_grid}), var=pd.DataFrame(index=genes)).write(truth_path)
    ad.AnnData(X=truth_b0_raw.astype(np.float32), obs=pd.DataFrame({"age_numerical": ages_grid}), var=pd.DataFrame(index=genes)).write(tmp_path / "truth_branch0.h5ad")
    ad.AnnData(X=truth_b1_raw.astype(np.float32), obs=pd.DataFrame({"age_numerical": ages_grid}), var=pd.DataFrame(index=genes)).write(tmp_path / "truth_branch1.h5ad")
    (tmp_path / "metadata.json").write_text(json.dumps({"true_branch_age": 40.0}))

    markers_path = tmp_path / "markers.json"
    markers_path.write_text(json.dumps({"categories": {"syn": ["BDNF", "ARC"]}, "markers": ["BDNF", "ARC", "FOS"]}))

    # 1. Test GAM forward extrapolation covers t_test >= 65.0 (t_continuous reaches 74.5)
    cfg_extrap = Config()
    cfg_extrap.output_dir = str(tmp_path / "extrap_run")
    cfg_extrap.device = "cpu"
    cfg_extrap.mlflow.enabled = False
    cfg_extrap.data.data_root = str(tmp_path)
    cfg_extrap.data.brain_integrated_h5ad = str(raw_path)
    cfg_extrap.data.gtex_all_h5ad = str(raw_path)
    cfg_extrap.data.known_plasticity_markers = str(markers_path)
    cfg_extrap.data.are_all_data_used_for_train = False
    cfg_extrap.data.split_strategy = "age_window"
    cfg_extrap.data.holdout_windows = [[65.0, 100.0]]
    cfg_extrap.data.standardize_on_train_only = True
    cfg_extrap.node.model_type = "gam"
    cfg_extrap.node.inference_time_step = 40
    cfg_extrap.ae.epochs = 0
    cfg_extrap.stages.train_models = True
    cfg_extrap.stages.run_inference = True
    cfg_extrap.stages.evaluate_metrics = True
    cfg_extrap.stages.downstream = False
    cfg_extrap.stages.clustering = False
    cfg_extrap.stages.sindy = False
    cfg_extrap.stages.grn = False
    cfg_extrap.stages.causal = False
    cfg_extrap.stages.visualization = False

    res_extrap = NeuralODEPipeline(cfg_extrap).run()
    t_cont_saved = torch.load(
        Path(cfg_extrap.output_dir) / "checkpoints" / "t_continuous.pt",
        map_location="cpu",
        weights_only=False,
    )
    assert float(t_cont_saved.max().item()) >= 74.4, (
        f"Expected t_continuous to extrapolate to >=74.4, got {float(t_cont_saved.max().item())}"
    )
    assert "test_r2_mean" in res_extrap["metrics"]

    # 2. Test ground-truth Z-score alignment + branch-gate clamp flags on branched predictions
    out_branch_dir = tmp_path / "branch_eval_run"
    ckpt_dir = out_branch_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    # Train-like Z-scored predictions on ages_grid matching truth_b0_raw / truth_b1_raw
    b0_z = torch.tensor(((truth_b0_raw - mu_all) / sd_all), dtype=torch.float32)
    b1_z = torch.tensor(((truth_b1_raw - mu_all) / sd_all), dtype=torch.float32)
    T, C = n_grid, 4
    ckpt_payload = {
        "pred_z_samples": torch.zeros(2, T, C, 8),
        "mean_pred_x": b0_z,
        "std_pred_x": torch.ones(T, n_genes) * 0.2,
        "pred_x_node": b0_z.unsqueeze(1).expand(T, C, n_genes).clone(),
        "pred_x_samples_viz": b0_z.unsqueeze(0).expand(2, T, n_genes).clone(),
        "mean_pred_x_branch1": b1_z,
        "std_pred_x_branch1": torch.ones(T, n_genes) * 0.2,
        "pred_x_node_branch1": b1_z.unsqueeze(1).expand(T, C, n_genes).clone(),
        "num_genes": n_genes,
        "mc_samples": 2,
        "trajectory_mode": "branched_sb",
    }
    torch.save(ckpt_payload, ckpt_dir / "pred_x_samples.pt")
    torch.save(torch.tensor(ages_grid, dtype=torch.float32), ckpt_dir / "t_continuous.pt")

    # Save BranchedVectorFieldNet pinned to upper clamp (t_max=74.5, span=75 -> clamp_hi=70.75)
    vf_pinned = BranchedVectorFieldNet(latent_dim=8, num_branches=2, branch_age=70.75)
    torch.save(vf_pinned.state_dict(), ckpt_dir / "node_model.pt")

    cfg_eval = Config()
    cfg_eval.output_dir = str(out_branch_dir)
    cfg_eval.device = "cpu"
    cfg_eval.mlflow.enabled = False
    cfg_eval.data.data_root = str(tmp_path)
    cfg_eval.data.brain_integrated_h5ad = str(raw_path)
    cfg_eval.data.gtex_all_h5ad = str(raw_path)
    cfg_eval.data.known_plasticity_markers = str(markers_path)
    cfg_eval.data.ground_truth_grid_path = str(truth_path)
    cfg_eval.data.are_all_data_used_for_train = True
    cfg_eval.data.standardize_on_train_only = False
    cfg_eval.ae.hidden_dim = 8
    cfg_eval.node.trajectory_mode = "branched_sb"
    cfg_eval.node.num_branches = 2
    cfg_eval.node.branch_age = 70.75
    cfg_eval.model_load_dir = str(ckpt_dir)
    cfg_eval.stages.train_models = False
    cfg_eval.stages.run_inference = False
    cfg_eval.stages.evaluate_metrics = True
    cfg_eval.stages.evaluate_theoretical_metrics = True
    cfg_eval.stages.downstream = False
    cfg_eval.stages.clustering = False
    cfg_eval.stages.sindy = False
    cfg_eval.stages.grn = False
    cfg_eval.stages.causal = False
    cfg_eval.stages.visualization = False
    cfg_eval.plots.kinematic_score = False

    res_eval = NeuralODEPipeline(cfg_eval).run()
    m = res_eval["metrics"]
    assert m["truth_scale_aligned"] == 1.0
    assert m["branch_matched_mean_ISE"] < 1e-4
    assert np.isclose(m["true_branch_age_error"], abs(70.75 - 40.0), atol=1e-2)
    assert m["branch_age_hit_upper_clamp"] == 1.0
    assert m["branch_age_hit_lower_clamp"] == 0.0
    assert m["bifurcation_detected"] == 0.0

