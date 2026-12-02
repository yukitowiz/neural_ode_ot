#!/usr/bin/env python3
"""
Sync local experiment results and metrics to MLflow SQLite tracking store.
Scans for existing directories with metrics.json, logs metrics, parameters, and key artifacts.
"""

import argparse
import glob
import json
import os
import re
import sys
from datetime import datetime
from pathlib import Path

try:
    import mlflow
except ImportError:
    print("[ERROR] mlflow is not installed in the current environment.")
    sys.exit(1)

KEY_ARTIFACT_NAMES = [
    "summary.txt",
    "metrics.json",
    "training_loss_curves.png",
    "trajectory_dynamics_quality.png",
    "expression_heatmap.png",
    "hierarchical_clustermap.png",
    "hierarchical_clustermap_time_ordered.png",
    "hierarchical_clustermap_sindy_annotated.png",
    "hierarchical_clustermap_stratified_sindy_annotated.png",
    "hierarchical_clustermap_kinematic_balanced_sindy_annotated.png",
    "phase_portrait.png",
    "selected_genes_lineplot.png",
    "causal_network.png",
    "umap_gene_clusters_tier3_stratified.png",
    "discovery_summary_panel.png",
    "nonlinear_discovery_pairs.csv",
    "marker_cluster_summary.png",
    "marker_trajectory_comparison.png",
    "bifurcated_genes_trajectory_grid.png",
    "benchmark_radar_comparison.png",
    "kinematic_pathways_velocity.png",
    "go_enrichment_summary.png",
    "grn_top_hubs.png",
    "grn_top_hub_subnetwork.png",
    "grn_phase_portraits.png",
    "enrichment_map_filtered.png",
    "enrichment_map_full.png",
]

def parse_args():
    parser = argparse.ArgumentParser(description="Sync existing experiment results to MLflow")
    parser.add_argument("--tracking_uri", type=str, default="sqlite:///mlflow.db", help="MLflow tracking URI")
    parser.add_argument("--experiment_name", type=str, default="brain_aging_neural_ode", help="MLflow experiment name")
    parser.add_argument("--filter", type=str, default=None, help="Filter experiment names by substring")
    parser.add_argument("--max_runs", type=int, default=None, help="Maximum number of runs to sync")
    parser.add_argument("--dry_run", action="store_true", help="Print discovered experiments without logging")
    parser.add_argument("--update_artifacts", action="store_true", help="Update newly found artifacts for existing runs")
    return parser.parse_args()

def extract_timestamp(path_str: str) -> int:
    """Extract millisecond timestamp from path name or file modification time."""
    match = re.search(r"(\d{8})_(\d{6})", path_str)
    if match:
        try:
            dt = datetime.strptime(f"{match.group(1)}_{match.group(2)}", "%Y%m%d_%H%M%S")
            return int(dt.timestamp() * 1000)
        except ValueError:  # NO-SILENT-FALLBACK-EXEMPT: benign datetime parse probe; falls back to file mtime
            pass  # Regex matched digits that are not a valid datetime (e.g. invalid month)
    try:
        return int(os.path.getmtime(path_str) * 1000)
    except (OSError, FileNotFoundError) as exc:
        print(f"[STATUS: DEGRADED] getmtime failed for {path_str}: {exc}; using current time", file=sys.stderr)
        return int(datetime.now().timestamp() * 1000)

def find_candidate_experiments(search_roots, filter_kw=None):
    candidates = []
    for root in search_roots:
        pattern = os.path.join(root, "exp_*/**/metrics.json")
        for m_path in glob.glob(pattern, recursive=True):
            if filter_kw and filter_kw not in m_path:
                continue
            dir_path = os.path.dirname(m_path)
            candidates.append(dir_path)
        # Also check direct metrics.json under exp_*
        pattern2 = os.path.join(root, "exp_*/metrics.json")
        for m_path in glob.glob(pattern2):
            if filter_kw and filter_kw not in m_path:
                continue
            dir_path = os.path.dirname(m_path)
            if dir_path not in candidates:
                candidates.append(dir_path)

    # Remove duplicates and sort by timestamp
    candidates = sorted(list(set(candidates)), key=extract_timestamp)
    return candidates

def clean_run_name(dir_path: str) -> str:
    parts = Path(dir_path).parts
    known_regions = [
        "global", "ocx", "tc", "hip", "dfc", "amy", "a1c", "cbc", "cb",
        "ipc", "itc", "m1c", "md", "mfc", "ofc", "s1c", "stc", "str",
        "v1c", "vfc", "cge", "dth", "mge", "url", "m1c-s1c", "tcx", "pcx",
    ]
    if len(parts) >= 2 and (parts[-1] in known_regions or re.match(r"^exp_", parts[-2])):
        parent = parts[-2]
        region = parts[-1]
        parent_clean = re.sub(r"_\d{8}_\d{6}.*$", "", parent)
        if parent_clean == "exp":
            m = re.search(r"(\d{8})", parent)
            parent_clean = f"exp_{m.group(1)}" if m else "exp_legacy"
        clean_region = "global" if "global" in region else region
        return f"{parent_clean}/{clean_region}"
    else:
        name = parts[-1]
        parent_clean = re.sub(r"_\d{8}_\d{6}.*$", "", name)
        return f"{parent_clean}/global"

def main():
    args = parse_args()
    mlflow.set_tracking_uri(args.tracking_uri)
    experiment = mlflow.set_experiment(args.experiment_name)
    print(f"[INFO] Target MLflow Experiment: '{args.experiment_name}' (ID: {experiment.experiment_id}) at '{args.tracking_uri}'")

    candidates = find_candidate_experiments(["."], filter_kw=args.filter)
    if args.max_runs:
        candidates = candidates[-args.max_runs:]

    print(f"[INFO] Found {len(candidates)} experiment directories with metrics.")

    if args.dry_run:
        print("\n--- Dry Run: Discovered Experiments ---")
        for idx, c in enumerate(candidates, 1):
            run_name = clean_run_name(c)
            ts = datetime.fromtimestamp(extract_timestamp(c) / 1000).strftime("%Y-%m-%d %H:%M:%S")
            print(f"[{idx}/{len(candidates)}] {run_name} ({ts}) -> {c}")
        return

    # Fetch existing run names in experiment to avoid redundant duplicates
    client = mlflow.tracking.MlflowClient(tracking_uri=args.tracking_uri)
    existing_runs = mlflow.search_runs(
        experiment_ids=[experiment.experiment_id],
        output_format="list"
    )
    existing_run_names = {r.data.tags.get("source_dir", ""): r.info.run_id for r in existing_runs}

    synced_count = 0
    skipped_count = 0
    updated_artifacts_count = 0

    for idx, c in enumerate(candidates, 1):
        if c in existing_run_names:
            if args.update_artifacts:
                run_id = existing_run_names[c]
                try:
                    existing_artifacts = {a.path for a in client.list_artifacts(run_id)}
                except Exception as exc:
                    print(f"[STATUS: DEGRADED] list_artifacts failed for run {run_id}: {exc}", file=sys.stderr)
                    existing_artifacts = set()
                new_logged = 0
                for root, _, files in os.walk(c):
                    for f in files:
                        if f in KEY_ARTIFACT_NAMES and f not in existing_artifacts:
                            full_f = os.path.join(root, f)
                            try:
                                client.log_artifact(run_id, full_f)
                                new_logged += 1
                            except Exception as exc:
                                print(f"[STATUS: DEGRADED] log_artifact failed for {full_f}: {exc}", file=sys.stderr)
                if new_logged > 0:
                    updated_artifacts_count += 1
                    print(f"[{idx}/{len(candidates)}] Updated {new_logged} artifacts for: {clean_run_name(c)}")
            skipped_count += 1
            continue

        run_name = clean_run_name(c)
        ts_ms = extract_timestamp(c)
        metrics_file = os.path.join(c, "metrics.json")

        metrics_data = {}
        try:
            with open(metrics_file, "r") as mf:
                raw_m = json.load(mf)
                for k, v in raw_m.items():
                    if isinstance(v, (int, float)):
                        metrics_data[k] = float(v)
        except Exception as e:
            print(f"[WARN] Failed to load {metrics_file}: {e}")
            continue

        # Extract parameters from folder name or summary.txt
        params = {
            "source_dir": c,
            "run_name_clean": run_name,
        }
        if "/" in run_name:
            params["model_group"], params["region"] = run_name.split("/", 1)
        else:
            params["model_group"] = run_name
            params["region"] = "all"

        # Start MLflow Run
        with mlflow.start_run(
            experiment_id=experiment.experiment_id,
            run_name=run_name,
        ) as run:
            # Set source dir and experiment tags
            mlflow.set_tag("source_dir", c)
            mlflow.set_tag("original_timestamp", datetime.fromtimestamp(ts_ms / 1000).strftime("%Y-%m-%d %H:%M:%S"))
            if "/" in run_name:
                exp_n, reg_n = run_name.split("/", 1)
            else:
                exp_n, reg_n = run_name, "global"
            mlflow.set_tag("experiment_name", exp_n)
            mlflow.set_tag("experiment_group", exp_n)
            mlflow.set_tag("group", exp_n)
            mlflow.set_tag("brain_region", reg_n)
            mlflow.set_tag("region", reg_n)

            # Log parameters
            mlflow.log_params(params)

            # Log metrics
            if metrics_data:
                mlflow.log_metrics(metrics_data)

            # Log key artifacts
            for root, _, files in os.walk(c):
                for f in files:
                    if f in KEY_ARTIFACT_NAMES:
                        full_f = os.path.join(root, f)
                        try:
                            mlflow.log_artifact(full_f)
                        except Exception as exc:
                            print(f"[STATUS: DEGRADED] log_artifact failed for {full_f}: {exc}", file=sys.stderr)

        synced_count += 1
        print(f"[{idx}/{len(candidates)}] Synced: {run_name} (EMD: {metrics_data.get('emd', 'N/A')}, Smoothness: {metrics_data.get('smoothness', 'N/A')})")

    print(f"\n[DONE] Successfully synced {synced_count} runs (Skipped {skipped_count} existing, Updated artifacts for {updated_artifacts_count} runs).")
    print(f"[INFO] Access MLflow UI at: http://localhost:65000 (Experiment: {args.experiment_name})")

if __name__ == "__main__":
    main()
