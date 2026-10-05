import os
import tempfile
import pytest
from pipeline.config import Config, MLflowConfig, DiscoveryConfig
from pipeline.utils.mlflow_logger import MLflowTracker
from experiments.tools.sync_results_to_mlflow import KEY_ARTIFACT_NAMES

def test_mlflow_tracker_initialization():
    cfg = MLflowConfig(enabled=True, experiment_name="test_experiment", tracking_uri="sqlite:///mlflow.db")
    tracker = MLflowTracker(cfg)
    assert tracker.enabled is True
    assert tracker._mlflow is not None

def test_mlflow_tracker_logging():
    cfg = MLflowConfig(
        enabled=True,
        experiment_name="test_experiment",
        tracking_uri="sqlite:///mlflow.db",
        log_system_metrics=True,
        system_metrics_sampling_interval=1,
    )
    tracker = MLflowTracker(cfg)
    tracker.start_run(run_name="unit_test_run")
    tracker.set_tags({"brain_region": "hip", "model_family": "NeuralODE"})
    tracker.set_description("# Test Run Note")
    tracker.log_params({"test_param": "foo"})
    tracker.log_metrics({"test_metric": 0.1234})
    
    # Test step-based metric logging for loss curves
    for step in range(5):
        tracker.log_metric("train_loss", 1.0 / (step + 1), step=step)
    
    # Test artifact logging with artifact_path
    with tempfile.NamedTemporaryFile(suffix=".txt", delete=False) as f:
        f.write(b"unit test artifact")
        tmp_name = f.name
    try:
        tracker.log_artifact(tmp_name, artifact_path="reports/unit_tests")
    finally:
        if os.path.exists(tmp_name):
            os.remove(tmp_name)

    tracker.end_run(status="FINISHED")

def test_mlflow_tracker_disabled_safety():
    cfg = MLflowConfig(enabled=False)
    tracker = MLflowTracker(cfg)
    assert tracker.enabled is False
    # Safe no-ops
    tracker.start_run("should_not_run")
    tracker.set_tag("foo", "bar")
    tracker.set_tags({"a": "b"})
    tracker.set_description("note")
    tracker.log_params({"foo": "bar"})
    tracker.log_metric("loss", 0.5, step=1)
    tracker.log_metrics({"bar": 1.0})
    tracker.log_artifact("/nonexistent/path.png", artifact_path="test")
    tracker.end_run(status="FAILED")

def test_mlflow_system_metrics_config_defaults():
    cfg = MLflowConfig()
    assert cfg.log_system_metrics is True
    assert cfg.system_metrics_sampling_interval == 10
    assert cfg.system_metrics_samples_before_logging == 1

def test_discovery_top_n_config_defaults():
    disc_cfg = DiscoveryConfig()
    assert disc_cfg.top_k == 20
    assert disc_cfg.top_n_summary == 20
    assert disc_cfg.save_individual_plots is True

def test_key_artifact_names_completeness():
    required_artifacts = [
        "training_loss_curves.png",
        "trajectory_dynamics_quality.png",
        "hierarchical_clustermap_stratified_sindy_annotated.png",
        "hierarchical_clustermap_kinematic_balanced_sindy_annotated.png",
        "marker_cluster_summary.png",
        "marker_trajectory_comparison.png",
        "bifurcated_genes_trajectory_grid.png",
        "discovery_summary_panel.png",
        "kinematic_pathways_velocity.png",
        "go_enrichment_summary.png",
    ]
    for art in required_artifacts:
        assert art in KEY_ARTIFACT_NAMES, f"Missing {art} in KEY_ARTIFACT_NAMES"

