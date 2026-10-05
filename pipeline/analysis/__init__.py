from .causal import granger_causality_matrix
from .clustering import (
    optimize_umap_clustering,
    compute_dynamic_features,
    perform_kinematic_clustering,
    KinematicTrajectoryAnalyzer,
)
from .metrics import (
    compute_all_metrics,
    compute_emd,
    compute_smoothness,
    compute_local_continuity,
    evaluate_theoretical_metrics,
    evaluate_theoretical_consistency,
    compute_ise,
    compute_gap_ise,
    compute_dise,
    compute_peak_age_error,
    compute_turning_point_error,
    compute_coverage,
    compute_sampling_geometry,
)
from .sindy import (
    sindy_grid_search,
    run_cluster_sindy_analysis,
    evaluate_forward_stability,
)
from .discovery import analyze_non_linear_discovery
from .dim_reduction_validation import evaluate_dimension_reduction

__all__ = [
    "granger_causality_matrix",
    "optimize_umap_clustering",
    "compute_dynamic_features",
    "perform_kinematic_clustering",
    "compute_all_metrics",
    "compute_emd",
    "compute_smoothness",
    "compute_local_continuity",
    "evaluate_theoretical_metrics",
    "evaluate_theoretical_consistency",
    "compute_ise",
    "compute_gap_ise",
    "compute_dise",
    "compute_peak_age_error",
    "compute_turning_point_error",
    "compute_coverage",
    "compute_sampling_geometry",
    "sindy_grid_search",
    "run_cluster_sindy_analysis",
    "evaluate_forward_stability",
    "analyze_non_linear_discovery",
    "evaluate_dimension_reduction",
]
