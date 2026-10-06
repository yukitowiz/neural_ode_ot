import subprocess
import sys
from pathlib import Path
import pytest


def test_benchmark_runner_and_visualizer_pipeline(tmp_path):
    repo_root = Path(__file__).resolve().parent.parent
    sim_script = repo_root / "benchmark/lifelong_wfr_minimax_code/simulate_lifelong_anndata.py"
    bench_script = repo_root / "benchmark/lifelong_wfr_minimax_code/run_benchmark.py"
    viz_script = repo_root / "benchmark/lifelong_wfr_minimax_code/visualize_lifelong_benchmark.py"

    data_dir = tmp_path / "sim"
    bench_out = tmp_path / "bench_out"
    viz_out = tmp_path / "viz_out"

    # Step 1: Generate small simulated dataset
    cmd_sim = [
        sys.executable, str(sim_script),
        "--output-root", str(data_dir),
        "--n-genes", "30",
        "--n-samples", "40",
        "--replicates", "1",
        "--scenarios", "brainspan_gtex_like",
    ]
    subprocess.run(cmd_sim, check=True, capture_output=True, text=True)

    obs_file = data_dir / "brainspan_gtex_like/replicate_000/observations.h5ad"
    truth_file = data_dir / "brainspan_gtex_like/replicate_000/truth_grid.h5ad"
    assert obs_file.exists()
    assert truth_file.exists()

    # Step 2: Run benchmark runner (spline model for fast test)
    cmd_bench = [
        sys.executable, str(bench_script),
        "--observations", str(obs_file),
        "--truth-grid", str(truth_file),
        "--output", str(bench_out),
        "--gene-panel", "20",
        "--models", "spline",
    ]
    subprocess.run(cmd_bench, check=True, capture_output=True, text=True)

    pred_file = bench_out / "truth_grid_with_predictions.h5ad"
    metrics_file = bench_out / "gene_metrics.csv"
    assert pred_file.exists()
    assert metrics_file.exists()

    # Step 3: Run benchmark visualizer
    cmd_viz = [
        sys.executable, str(viz_script),
        "--observations", str(obs_file),
        "--predictions", str(pred_file),
        "--metrics", str(metrics_file),
        "--output", str(viz_out),
    ]
    subprocess.run(cmd_viz, check=True, capture_output=True, text=True)

    assert (viz_out / "figure_01_sampling_design.png").exists()
    assert (viz_out / "figure_02_expression_landscape.png").exists()
    assert (viz_out / "figure_03_gene_gallery.png").exists()
    assert (viz_out / "figure_04_error_distributions.png").exists()
    assert (viz_out / "figure_05_error_uncertainty_density.png").exists()
