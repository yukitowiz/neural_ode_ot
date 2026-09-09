import argparse
import json
import os
import sys
import torch
import yaml
from scipy.interpolate import interp1d

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from pipeline.core.data import load_data
from pipeline.config import DataConfig
from pipeline.core.evaluation import compute_trajectory_metrics


def evaluate_directory(results_dir, h5ad_path, region=None):
    pred_x_file = os.path.join(results_dir, "checkpoints", "pred_x_samples.pt")
    t_cont_file = os.path.join(results_dir, "checkpoints", "t_continuous.pt")

    if not os.path.exists(pred_x_file) or not os.path.exists(t_cont_file):
        print(f"Prediction files not found in {results_dir}")
        return

    checkpoint_data = torch.load(pred_x_file, map_location="cpu", weights_only=False)
    t_continuous = torch.load(t_cont_file, map_location="cpu", weights_only=False)

    if isinstance(checkpoint_data, dict):
        mean_pred_x = checkpoint_data["mean_pred_x"].numpy()  # [T, genes]
    else:
        # Legacy backward compatibility support
        mean_pred_x = checkpoint_data.mean(dim=(0, 2)).numpy()  # [T, genes]

    data_cfg = DataConfig(brain_integrated_h5ad=h5ad_path)

    # Extract config if available (look in parent if not in region dir)
    yaml_files = [f for f in os.listdir(results_dir) if f.endswith(".yaml")]
    if not yaml_files and region is not None:
        parent_dir = os.path.dirname(results_dir)
        yaml_files = [
            os.path.join(parent_dir, f)
            for f in os.listdir(parent_dir)
            if f.endswith(".yaml")
        ]
    else:
        yaml_files = [os.path.join(results_dir, f) for f in yaml_files]

    if yaml_files:
        with open(yaml_files[0]) as f:
            cfg_dict = yaml.safe_load(f)
            data_cfg.age_holdout_min = cfg_dict.get("preprocessing", {}).get(
                "age_holdout_min", 30.0
            )
            data_cfg.age_holdout_max = cfg_dict.get("preprocessing", {}).get(
                "age_holdout_max", 40.0
            )
            data_cfg.target_region = region

    _, _, _, _, x_test, t_test = load_data(data_cfg)

    # Interpolate predicted trajectory to actual test cell ages
    f_interp = interp1d(
        t_continuous.numpy(), mean_pred_x, axis=0, fill_value="extrapolate"
    )
    pred_at_test = f_interp(t_test.numpy())

    metrics = compute_trajectory_metrics(pred_at_test, x_test.numpy())

    metrics_path = os.path.join(results_dir, "metrics.json")
    if os.path.exists(metrics_path):
        with open(metrics_path, "r") as f:
            existing = json.load(f)
            metrics["emd"] = existing.get("emd")

    sindy_terms = "N/A"
    summary_path = os.path.join(results_dir, "summary.txt")
    if os.path.exists(summary_path):
        with open(summary_path, "r") as f:
            for line in f:
                if "total_nonzero_terms" in line:
                    sindy_terms = line.split(":")[-1].strip()
    metrics["sindy_terms"] = sindy_terms

    print(f"--- Results for {results_dir} ---")
    print(f"R2 Mean: {metrics.get('r2_mean'):.4f}")
    print(f"R2 Median: {metrics.get('r2_median'):.4f}")
    print(f"MSE: {metrics.get('mse'):.4f}")
    print(f"EMD: {metrics.get('emd', 'N/A')}")
    print(f"SINDy Terms: {metrics.get('sindy_terms')}")


def main(results_dir, h5ad_path):
    if os.path.exists(os.path.join(results_dir, "checkpoints")):
        evaluate_directory(results_dir, h5ad_path)
    else:
        for region in os.listdir(results_dir):
            region_dir = os.path.join(results_dir, region)
            if os.path.isdir(region_dir) and os.path.exists(
                os.path.join(region_dir, "checkpoints")
            ):
                # The region value might need to exactly match the AnnData column,
                # but unified_pipeline_runner uses lowercase/safe names for dirs.
                # Here we just pass the original string or None, load_data expects exact string,
                # but if region='global', load_data should get None.
                region_val = None if region.lower() == "global" else region
                evaluate_directory(region_dir, h5ad_path, region=region_val)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--results_dir", type=str, required=True)
    parser.add_argument(
        "--adata_path", type=str, default="./data/brain_aging_integrated_filtered.h5ad"
    )
    args = parser.parse_args()
    main(args.results_dir, args.adata_path)
