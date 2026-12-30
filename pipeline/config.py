from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

try:
    import yaml  # type: ignore
except ImportError as exc:  # NO-SILENT-FALLBACK-EXEMPT: optional PyYAML deferred ImportError raised in from_yaml
    yaml = None
    _YAML_IMPORT_ERROR = exc


@dataclass
class GeneFilteringConfig:
    filter_low_variance: bool = True
    variance_percentile: float = 30.0
    filter_mitochondrial_genes: bool = True
    filter_protein_coding_genes_file_path: str | None = "data/protein-coding_gene.txt"
    n_hvg: int | None = None


@dataclass
class DataConfig:
    data_root: str = "./data"

    # Raw Data Paths
    raw_gtex_expr_file: str = (
        "GTEx/data/GTEx_Analysis_2017-06-05_v8_RNASeQCv1.1.9_gene_tpm.gct.gz"
    )
    raw_gtex_sample_meta_file: str = (
        "GTEx/data/GTEx_Analysis_v8_Annotations_SampleAttributesDS.txt"
    )
    raw_gtex_subject_meta_file: str = (
        "GTEx/data/GTEx_Analysis_v8_Annotations_SubjectPhenotypesDS.txt"
    )
    raw_brainspan_dir: str = "BrainSpan_Analysis/genes_matrix_csv"

    use_integrated_data: bool = True
    batch_correction_method: str = "combat"
    batch_correction_scope: str = "regional"
    combat_covariates: list[str] = field(default_factory=lambda: ["age_numerical"])
    scale_max_value: float = 10.0
    brain_integrated_h5ad: str = f"{data_root}/brain_aging_integrated.h5ad"
    gtex_all_h5ad: str = f"{data_root}/gtex.h5ad"
    gtex_brain_h5ad: str = f"{data_root}/gtex_brain.h5ad"
    known_plasticity_markers: str = f"{data_root}/known_plasticity_markers.json"
    ground_truth_grid_path: str | None = None
    are_all_data_used_for_train: bool = True
    test_age_min: float = 30.0
    test_age_max: float = 40.0
    seed: int = 42
    filtering: GeneFilteringConfig = field(default_factory=GeneFilteringConfig)
    # Extra preprocessing settings from GAM/Legacy
    age_column: str = "age_numerical"

    @property
    def suffix(self) -> str:
        method = getattr(self, "batch_correction_method", "combat")
        scope = getattr(self, "batch_correction_scope", "global")
        covs = (
            "_".join(getattr(self, "combat_covariates", []))
            if getattr(self, "combat_covariates", [])
            else "none"
        )
        return f"{method}_{scope}_cov_{covs}"

    @property
    def h5ad_path(self) -> str:
        base = (
            self.brain_integrated_h5ad
            if self.use_integrated_data
            else self.gtex_brain_h5ad
        )
        return base.replace(".h5ad", f"_filtered_{self.suffix}.h5ad")

    standardize_on_train_only: bool = True
    min_genes_per_sample: int = 1
    min_samples_per_gene: int = 1
    drop_all_nan_genes: bool = True
    drop_all_nan_samples: bool = True
    run_per_region: bool = True
    global_model_regional_inference: bool = False
    region_column: str = "structure_acronym"
    target_region: str | None = None
    retain_unique_regions: bool = False
    min_cells_per_region: int = 50
    split_strategy: str = "none"  # "none", "age_window", "donor_holdout", "donor_kfold"
    holdout_windows: list[list[float]] = field(default_factory=list)
    donor_column: str = "donor_id"
    donor_holdout_frac: float = 0.2
    cv_n_folds: int = 5
    cv_fold_index: int = 0
    random_holdout_frac: float = 0.5

@dataclass
class AutoencoderConfig:
    model_type: str = "robust"  # robust, transformer, time_aware, time_aware_mlp, vae
    hidden_dim: int = 64
    ffn_multiplier: int = 4
    epochs: int = 30
    lr: float = 1e-3
    batch_size: int = 64
    use_covariance_loss: bool = False
    cov_loss_weight: float = 0.05
    use_distribution_matching: bool = False
    mmd_weight: float = 0.05
    swd_weight: float = 0.05
    ae_pretrain_epochs: int = 30
    ae_finetune_epochs: int = 30
    use_condition: bool = False
    condition_columns: list[str] = field(default_factory=lambda: ["structure_acronym"])
    region_balanced_sampling: bool = False


@dataclass
class NodeConfig:
    model_type: str = "node"  # node, sde, phoenix
    dropout_p: float = 0.1
    epochs: int = 150
    lr: float = 1e-3
    use_diversity_loss: bool = True
    diversity_weight: float = 0.1
    use_covariance_loss: bool = False
    cov_loss_weight: float = 0.1
    use_mmd_loss: bool = False
    mmd_loss_weight: float = 0.1
    use_swd_loss: bool = False
    swd_loss_weight: float = 0.1
    swd_projections: int = 16
    trapping_enabled: bool = False
    trapping_weight: float = 0.1
    trapping_margin: float = 0.0
    use_sde_loss: bool = False
    sde_diffusion_weight: float = 0.1
    sde_num_samples: int = 16
    method: str = "rk4"
    t_continuous_steps: int = 100
    forward_check_steps: int = 100
    forward_blowup_threshold: float = 1000.0
    # PHOENIX specific
    hill_n: float = 2.0
    hill_k: float = 1.0
    prior_network_mask_path: str | None = None
    prior_penalty_weight: float = 0.1
    inference_time_step: int = t_continuous_steps
    use_condition: bool = False
    condition_columns: list[str] = field(default_factory=lambda: ["structure_acronym"])

    batch_size: int = 64

    # --- Training Method (Axis 1: OT-FM) ---
    training_method: str = "trajectory_matching"  # "trajectory_matching" (legacy), "flow_matching" (Axis 1)
    ot_coupling_reg: float = 0.05
    fm_batch_size: int = 256

    # --- Trajectory Mode (Axis 2: Mixture / Branched SB) ---
    trajectory_mode: str = "single"  # "single" (legacy), "branched_mixture" (2-A), "branched_sb" (2-B)
    num_branches: int = 2
    branch_age: float = 45.0             # 分岐初期年齢 (years)
    learnable_branch_age: bool = True    # データから分岐年齢を学習するかどうか
    branch_transition_width: float = 5.0
    branch_age_lr_scale: float = 6.0
    branch_gate_reg: float = 0.05
    sb_diffusion_scale: float = 0.05
    sb_bridge_type: str = "standard"     # "standard", "normalized", "unit"
    sb_bridge_dt_ref: float = 4.0

    # --- Optimization & Learning Rate Scheduler (Action A) ---
    lr_scheduler: str = "none"           # "none", "cosine", "plateau"
    lr_min: float = 1e-5
    warmup_epochs: int = 0

    # --- Temporal Coordinates (Action B-2) ---
    time_space: str = "linear"           # "linear", "log"
    log_time_offset: float = 1.0


@dataclass
class TCAConfig:
    enabled: bool = False
    w_prop_path: str | None = None
    target_cell_type: str | None = None


@dataclass
class DeconvolutionConfig:
    enabled: bool = False
    mode: str = "none"  # "none", "residualize_proportions", "condition_proportions"
    ref_age_min: float = 20.0
    ref_age_max: float = 30.0
    ridge_alpha: float = 1.0
    num_age_bins: int = 15
    marker_json_path: str | None = None


@dataclass
class BINNConfig:
    enabled: bool = False
    pathway_mask_path: str | None = None
    target_column: str = "age_numerical"
    learning_rate: float = 1e-3
    epochs: int = 100
    batch_size: int = 32


@dataclass
class OTConfig:
    num_bins: int = 30
    reg_start: float = 0.1
    reg_end: float = 0.01
    sinkhorn_eps: float = 0.1
    unbalanced: bool = False
    reg_m: float = 1.0
    normalize_cells: bool = True
    max_cells: int = 512
    smooth: bool = False
    time_space: str = "linear"           # "linear", "log"
    log_time_offset: float = 1.0


@dataclass
class SINDyConfig:
    degree: int = 2
    include_interaction: bool = False
    threshold: float = 0.01
    alpha: float = 0.05
    thresholds_grid: tuple[float, ...] | list[float] | None = None
    differentiation: str = "FiniteDifference"
    feature_standardize: bool = True
    optimizer: str = "STLSQ"
    smoothing: dict[str, Any] = field(default_factory=dict)


@dataclass
class GRNConfig:
    enabled: bool = True
    mode: str = "singlecell"  # 'singlecell' or 'pseudobulk'
    target_cell_type: str | None = None  # e.g., 'Excitatory_L2_L3'
    tf_list_path: str = "data/DatabaseExtract_v_1.01.txt"
    arboreto_seed: int = 42
    dask_kwargs: dict = field(
        default_factory=lambda: {"n_workers": 4, "threads_per_worker": 1}
    )
    importance_quantile: float = 0.99
    save_network_graph: bool = True
    top_hubs_n: int = 20
    run_decoupler: bool = True
    run_gsea: bool = True
    gsea_top_n: int = 200
    prior_enrichment_audit: bool = False
    prior_top_k: int = 50
    prior_permutations: int = 1000
    insilico_perturbation: bool = False
    perturbation_age: float = 40.0
    perturbation_top_tfs: int = 10
    perturbation_young_min: float = 20.0
    perturbation_young_max: float = 30.0


@dataclass
class ClusteringConfig:
    n_clusters: int = 8
    umap_n_neighbors: int = 15
    umap_min_dist: float = 0.1
    umap_metric: str = "euclidean"
    random_state: int = 42
    ablation_min_clusters: int = 4
    ablation_max_clusters: int = 8
    novel_marker_criterion: str = "variance"  # "variance", "peak", "tv", "accel"


@dataclass
class OutputConfig:
    save_equations: bool = True
    save_plots: bool = True
    save_metrics: bool = True
    save_diagnostics: bool = False
    cache_distance_matrix: bool = False
    keep_code_snapshot: bool = True
    dpi: int = 300
    plot_dir_name: str = "plots"
    enable_tier3_viz: bool = True
    enable_tier4_viz: bool = True
    output_dir: str | None = None


@dataclass
class PlotConfig:
    # Individual plot enable flags. Default True require explicit disabling in config.
    hierarchical_clustermap: bool = True
    hierarchical_clustermap_time_ordered: bool = True
    hierarchical_clustermap_sindy_annotated: bool = True
    clustermap_metric: str = "cityblock"  # L1 distance for clustering in heatmaps
    top_trajectories_unified: bool = True
    top_n_markers: int = 30
    top_n_heatmap: int = 100
    top5_markers: bool = True
    kinematic_score: bool = True
    kinematic_umap: bool = False
    # Additional outputs
    save_metrics_json: bool = True
    save_git_info_json: bool = True


@dataclass
class CausalConfig:
    top_n_genes: int = 20
    maxlag: int = 2
    p_value_threshold: float = 0.05


@dataclass
class GAMConfig:
    spline_df: int = 5
    spline_degree: int = 3
    smoothing_alpha: float = 0.05
    fit_method: str = "glm_gam"
    extrapolation_grid_points: int = 100
    predict_intervals: bool = True
    interval_alpha: float = 0.05
    fit_space: str = "gene"  # "gene" or "latent"
    n_jobs: int = -1
    knot_strategy: str = "quantile"  # "quantile" or "uniform"
    penalty_type: str = "ridge"  # "ridge" or "pspline"


@dataclass
class DreamletConfig:
    backend: str = "log_poly"  # "log_poly" (fast Python) or "dreamlet" (R variancePartition/dreamlet)
    degree: int = 2
    log_transform: bool = True
    fit_space: str = "gene"  # "gene" or "latent"
    smoothing_alpha: float = 0.01
    use_donor_random_effects: bool = True
    covariates: list[str] = field(default_factory=lambda: ["sex"])
    rscript_path: str = "scripts/fit_dreamlet_model.R"
    n_jobs: int = -1


@dataclass
class DiscoveryConfig:
    enabled: bool = True
    corr_threshold: float = 0.2
    top_k: int = 20
    top_n_summary: int = 20
    save_individual_plots: bool = True


@dataclass
class StagesConfig:
    train_models: bool = True
    run_inference: bool = True
    evaluate_metrics: bool = True
    evaluate_theoretical_metrics: bool = True
    downstream: bool = True  # Phase 2: Downstream Analysis (Kinematics, SINDy, GRN, BINN, etc.)
    # Fine-grained controls for downstream
    clustering: bool = True
    sindy: bool = True
    grn: bool = True
    causal: bool = True
    visualization: bool = True


@dataclass
class MLflowConfig:
    enabled: bool = True
    experiment_name: str = "brain_aging_neural_ode"
    tracking_uri: str | None = "sqlite:///mlflow.db"
    run_name: str | None = None
    log_artifacts: bool = True
    log_system_metrics: bool = True
    system_metrics_sampling_interval: int = 10
    system_metrics_samples_before_logging: int = 1


@dataclass
class Config:
    stages: StagesConfig = field(default_factory=StagesConfig)
    data: DataConfig = field(default_factory=DataConfig)
    ae: AutoencoderConfig = field(default_factory=AutoencoderConfig)
    node: NodeConfig = field(default_factory=NodeConfig)
    ot: OTConfig = field(default_factory=OTConfig)
    sindy: SINDyConfig = field(default_factory=SINDyConfig)
    clustering: ClusteringConfig = field(default_factory=ClusteringConfig)
    outputs: OutputConfig = field(default_factory=OutputConfig)
    plots: PlotConfig = field(default_factory=PlotConfig)
    grn: GRNConfig = field(default_factory=GRNConfig)
    tca: TCAConfig = field(default_factory=TCAConfig)
    deconv: DeconvolutionConfig = field(default_factory=DeconvolutionConfig)
    binn: BINNConfig = field(default_factory=BINNConfig)
    gam: GAMConfig = field(default_factory=GAMConfig)
    dreamlet: DreamletConfig = field(default_factory=DreamletConfig)
    causal: CausalConfig = field(default_factory=CausalConfig)
    discovery: DiscoveryConfig = field(default_factory=DiscoveryConfig)
    mlflow: MLflowConfig = field(default_factory=MLflowConfig)
    output_dir: str = "./results_merged"
    exact_output_dir: bool = False
    model_load_dir: str | None = None
    method_name: str = "leiden"
    target_name: str = "position"  # "x_gene_features", "NODE_trajectory", "position", "velocity", "acceleration", "integrated", "dynamic_features"
    device: str = "cpu"
    verbose: bool = True
    seed: int = 42
    mc_samples: int = 30

    @classmethod
    def from_yaml(cls, path: str) -> "Config":
        payload = _read_structured(path)
        payload = _normalize_legacy_payload(payload)
        cfg = cls()
        return _merge_config(cfg, payload)


def _read_structured(path: str) -> dict[str, Any]:
    if yaml is None:
        raise ImportError("PyYAML is required to load config files.")
    text = Path(path).read_text(encoding="utf-8")
    data = yaml.safe_load(text)
    return data or {}


def _strip_comments(d: Any) -> Any:
    if isinstance(d, dict):
        return {k: _strip_comments(v) for k, v in d.items() if k != "_comment"}
    return d


def _normalize_legacy_payload(payload: dict[str, Any]) -> dict[str, Any]:
    payload = _strip_comments(payload)

    # 0. pop metadata / manifest keys that are not in Config
    for meta_key in (
        "name",
        "notes",
        "run_tags",
        "comparison",
        "evaluation",
        "phase3",
        "tier2_experiments",
        "tier3_experiments",
    ):
        payload.pop(meta_key, None)

    # 1. gene_filtering block -> data.filtering
    if "gene_filtering" in payload:
        gf = payload.pop("gene_filtering")
        payload.setdefault("data", {}).setdefault("filtering", {}).update(gf)

    # 2. preprocessing block -> data mappings
    if "preprocessing" in payload:
        p = payload.pop("preprocessing")
        d = payload.setdefault("data", {})
        if "age_holdout_min" in p:
            d["test_age_min"] = p["age_holdout_min"]
        if "age_holdout_max" in p:
            d["test_age_max"] = p["age_holdout_max"]

        # Move other preproc keys to data root for now to match DataConfig
        for k in [
            "age_column",
            "standardize_on_train_only",
            "min_genes_per_sample",
            "min_samples_per_gene",
            "drop_all_nan_genes",
            "drop_all_nan_samples",
        ]:
            if k in p:
                d[k] = p[k]

        if "filter_low_variance" in p:
            d.setdefault("filtering", {})["filter_low_variance"] = p[
                "filter_low_variance"
            ]
        if "variance_percentile" in p:
            d.setdefault("filtering", {})["variance_percentile"] = p[
                "variance_percentile"
            ]

    # 3. training block mappings
    if "training" in payload:
        t = payload.pop("training")
        ae = payload.setdefault("ae", {})
        node = payload.setdefault("node", {})
        ot = payload.setdefault("ot", {})

        if "ae_pretrain_epochs" in t:
            ae["ae_pretrain_epochs"] = t["ae_pretrain_epochs"]
        if "ae_finetune_epochs" in t:
            ae["ae_finetune_epochs"] = t["ae_finetune_epochs"]
        if "autoencoder_pretrain_epochs" in t:
            ae["ae_pretrain_epochs"] = t["autoencoder_pretrain_epochs"]
        if "autoencoder_finetune_epochs" in t:
            ae["ae_finetune_epochs"] = t["autoencoder_finetune_epochs"]

        if "node_train_epochs" in t:
            node["epochs"] = t["node_train_epochs"]
        if "node_training_steps" in t:
            node["epochs"] = t["node_training_steps"]
        if "t_continuous_steps" in t:
            node["t_continuous_steps"] = t["t_continuous_steps"]
        if "forward_check_steps" in t:
            node["forward_check_steps"] = t["forward_check_steps"]
        if "forward_blowup_threshold" in t:
            node["forward_blowup_threshold"] = t["forward_blowup_threshold"]

        if "mc_samples" in t:
            payload["mc_samples"] = t["mc_samples"]
        if "mc_dropout_samples" in t:
            payload["mc_samples"] = t["mc_dropout_samples"]

        if "ot_num_bins" in t:
            ot["num_bins"] = t["ot_num_bins"]

    # 4. node & ot sub-block internal mappings
    if "node" in payload and isinstance(payload["node"], dict):
        n = payload["node"]
        if "swd_num_projections" in n:
            n["swd_projections"] = n.pop("swd_num_projections")

    if "ot" in payload and isinstance(payload["ot"], dict):
        ot_blk = payload["ot"]
        if "epsilon" in ot_blk:
            ot_blk.setdefault("sinkhorn_eps", ot_blk.pop("epsilon"))
            ot_blk.pop("epsilon", None)
        if "n_bins" in ot_blk:
            ot_blk.setdefault("num_bins", ot_blk.pop("n_bins"))
            ot_blk.pop("n_bins", None)

    # 5. legacy model block mapping (e.g. model: type: gam)
    if "model" in payload and isinstance(payload["model"], dict):
        m = payload.pop("model")
        if m.get("type") == "gam":
            payload.setdefault("node", {})["model_type"] = "gam"

    # 6. outputs block mappings (e.g. outputs: output_dir: ...)
    if "outputs" in payload and isinstance(payload["outputs"], dict):
        if "output_dir" in payload["outputs"]:
            out_d = payload["outputs"].pop("output_dir")
            payload.setdefault("output_dir", out_d)
        valid_out_fields = {f.name for f in dataclasses.fields(OutputConfig)}
        payload["outputs"] = {
            k: v for k, v in payload["outputs"].items() if k in valid_out_fields
        }

    return payload


def _merge_config(obj: Any, payload: dict[str, Any]) -> Any:
    for key, value in payload.items():
        if hasattr(obj, key):
            current = getattr(obj, key)
            if dataclasses.is_dataclass(current) and isinstance(value, dict):
                _merge_config(current, value)
            else:
                setattr(obj, key, value)
        else:
            raise ValueError(f"Unknown configuration key '{key}' for {obj.__class__.__name__}")
    return obj
