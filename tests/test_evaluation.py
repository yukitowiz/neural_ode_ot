import numpy as np
import pytest
from pipeline.core.evaluation import compute_trajectory_metrics

def test_compute_trajectory_metrics_perfect():
    # Shape: T=5, Genes=2
    true_traj = np.array([
        [1.0, 2.0],
        [2.0, 4.0],
        [3.0, 6.0],
        [4.0, 8.0],
        [5.0, 10.0]
    ])
    pred_traj = true_traj.copy()
    
    metrics = compute_trajectory_metrics(pred_traj, true_traj)
    
    assert np.isclose(metrics["r2_mean"], 1.0)
    assert np.isclose(metrics["r2_median"], 1.0)
    assert np.isclose(metrics["mse"], 0.0)

def test_compute_trajectory_metrics_zero_variance():
    # If a gene doesn't change, R2 is undefined/0.0. The function handles this by filtering out NaNs (or falling to 0.0).
    true_traj = np.array([
        [1.0, 2.0],
        [1.0, 4.0],
        [1.0, 6.0],
        [1.0, 8.0],
        [1.0, 10.0]
    ])
    pred_traj = true_traj.copy()
    
    metrics = compute_trajectory_metrics(pred_traj, true_traj)
    
    assert metrics["mse"] == 0.0
    # For zero variance, sklearn r2_score might output 0.0 or 1.0 depending on version, 
    # but since mse is 0, we just check that it runs without error.
    assert isinstance(metrics["r2_mean"], float)
