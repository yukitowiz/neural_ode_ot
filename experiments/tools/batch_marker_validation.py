#!/usr/bin/env python3
"""Batch Marker Validation - Run validation across multiple experiments and rank them.
Usage (absolute_percentile mode - default, no baseline needed):
    python batch_marker_validation.py --experiments experiments/runs/exp_0* --output-dir experiments/analysis/batch_validation/
Usage (relative mode - compare to baseline):
    python batch_marker_validation.py --experiments experiments/runs/exp_0* --baseline-name exp_001_baseline_20260419_004858_146779 --output-dir experiments/analysis/batch_validation/ --comparison-mode relative
Comparison Modes:
  - relative: Relative improvement vs baseline (requires --baseline-name)
  - absolute_percentile: Absolute percentile rank (default, no baseline needed) ✅
  - min_baseline: Relative to worst-performing experiment (all values positive)
  - n_improved: Direct comparison by number of improved markers
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import glob
import csv
import subprocess
import shutil
import logging
import statistics
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass
from datetime import datetime

logging.basicConfig(level=logging.INFO, format='%(levelname)-8s: %(message)s')
logger = logging.getLogger(__name__)


@dataclass
class ExperimentRanking:
    """Results for ranking experiments."""
    experiment_name: str
    run_dir: str
    mean_improvement: Optional[float]
    mean_percentile: Optional[float]
    n_improved: int
    n_degraded: int
    categories_summary: Dict[str, Dict]
    raw_results: Dict
    comparison_value: Optional[float] = None


def find_experiment_dirs(patterns: List[str]) -> List[str]:
    """Find experiment directories matching patterns."""
    dirs = set()
    for pattern in patterns:
        dirs.update(glob.glob(pattern))
    return sorted(dirs)


def run_validation(run_dir: str, baseline_name: str, temp_output_dir: str) -> Optional[Dict]:
    """Run marker_validation_v2.py on a single experiment. Returns the parsed results JSON."""
    try:
        cmd = ["python", "experiments/tools/marker_validation_v2.py", "--runs", run_dir, "--baseline-name", baseline_name, "--output-dir", temp_output_dir]
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
        if result.returncode != 0:
            logger.warning(f"Validation failed for {run_dir}")
            return None
        results_file = Path(temp_output_dir) / "marker_validation_results.json"
        if results_file.exists():
            with open(results_file) as f:
                return json.load(f)
    except subprocess.TimeoutExpired:
        logger.warning(f"Validation timed out for {run_dir}")
    except Exception as e:
        logger.warning(f"Error validating {run_dir}: {e}")
    return None


def compute_experiment_stats(results: Dict) -> Tuple[Optional[float], Optional[float], int, int]:
    """Compute aggregate statistics across all categories. Returns: (mean_improvement, mean_percentile, n_improved, n_degraded)"""
    improvements = []
    percentiles = []
    n_improved = 0
    n_degraded = 0
    for marker_data in results.get("results_by_gene", {}).values():
        if marker_data.get("rank_improvement_pct") is not None:
            imp = marker_data["rank_improvement_pct"]
            improvements.append(imp)
            if imp > 0:
                n_improved += 1
            elif imp < 0:
                n_degraded += 1
        if marker_data.get("best_percentile") is not None:
            percentiles.append(marker_data["best_percentile"])
    mean_imp = statistics.mean(improvements) if improvements else None
    mean_pct = statistics.mean(percentiles) if percentiles else None
    return mean_imp, mean_pct, n_improved, n_degraded


def parse_category_stats(category_csv_path: str) -> Dict[str, Dict]:
    """Parse category_statistics.csv into a dict."""
    stats = {}
    try:
        with open(category_csv_path) as f:
            for row in csv.DictReader(f):
                category = row.get("category", "unknown")
                stats[category] = {"n_markers": int(row.get("n_markers", 0)), "mean_improvement": float(row.get("mean_improvement_pct", "nan")) if row.get("mean_improvement_pct", "").lower() != "none" else None, "n_improved": int(row.get("n_improved", 0)), "n_degraded": int(row.get("n_degraded", 0)), "mean_percentile": float(row.get("mean_best_percentile", "nan")) if row.get("mean_best_percentile", "").lower() != "none" else None}
    except Exception as e:
        logger.warning(f"Could not parse category stats: {e}")
    return stats


def rank_experiments_by_mode(rankings: List[ExperimentRanking], mode: str, baseline_name: Optional[str] = None, metric: str = "mean_improvement") -> List[Tuple[int, ExperimentRanking]]:
    """Rank experiments by comparison mode. Modes: 'relative', 'absolute_percentile', 'min_baseline', 'n_improved'"""
    if mode == "relative":
        if not baseline_name:
            raise ValueError("--baseline-name is required for relative mode")
        baseline = next((r for r in rankings if r.experiment_name == baseline_name), None)
        if not baseline:
            raise ValueError(f"Baseline experiment '{baseline_name}' not found")
        baseline_val = baseline.mean_improvement if metric == "mean_improvement" else (baseline.mean_percentile if metric == "mean_percentile" else baseline.n_improved)
        if baseline_val is None:
            raise ValueError(f"Baseline has no valid {metric} score")
        valid_rankings = []
        for ranking in rankings:
            val = ranking.mean_improvement if metric == "mean_improvement" else (ranking.mean_percentile if metric == "mean_percentile" else ranking.n_improved)
            score = (val - baseline_val) if val is not None else float('-inf')
            ranking.comparison_value = score
            valid_rankings.append((score, ranking))
    elif mode == "absolute_percentile":
        valid_rankings = []
        for ranking in rankings:
            score = ranking.mean_percentile if ranking.mean_percentile is not None else float('-inf')
            ranking.comparison_value = score
            valid_rankings.append((score, ranking))
    elif mode == "min_baseline":
        min_score = float('inf')
        for ranking in rankings:
            score = ranking.mean_improvement if ranking.mean_improvement is not None else float('inf')
            if score < min_score:
                min_score = score
        if min_score == float('inf'):
            raise ValueError("No valid scores found")
        valid_rankings = []
        for ranking in rankings:
            score = ranking.mean_improvement if ranking.mean_improvement is not None else float('-inf')
            rel_score = score - min_score
            ranking.comparison_value = rel_score
            valid_rankings.append((rel_score, ranking))
    elif mode == "n_improved":
        valid_rankings = []
        for ranking in rankings:
            score = ranking.n_improved
            ranking.comparison_value = score
            valid_rankings.append((score, ranking))
    else:
        raise ValueError(f"Unknown comparison mode: {mode}")
    valid_rankings.sort(key=lambda x: x[0], reverse=True)
    return [(rank + 1, ranking) for rank, (_, ranking) in enumerate(valid_rankings)]


def write_ranking_csv(rankings: List[Tuple[int, ExperimentRanking]], output_path: str, mode: str):
    """Write rankings to CSV."""
    with open(output_path, 'w', newline='') as f:
        writer = csv.writer(f)
        if mode == "n_improved":
            writer.writerow(["rank", "experiment_name", "n_improved", "n_degraded", "mean_improvement_%", "mean_percentile_%", "run_dir"])
            for rank, exp in rankings:
                writer.writerow([rank, exp.experiment_name, exp.n_improved, exp.n_degraded, f"{exp.mean_improvement:.2f}" if exp.mean_improvement else "N/A", f"{exp.mean_percentile:.2f}" if exp.mean_percentile else "N/A", exp.run_dir])
        else:
            writer.writerow(["rank", "experiment_name", "comparison_value", "mean_improvement_%", "mean_percentile_%", "n_improved", "n_degraded", "run_dir"])
            for rank, exp in rankings:
                comp_val = f"{exp.comparison_value:.2f}" if exp.comparison_value is not None else "N/A"
                writer.writerow([rank, exp.experiment_name, comp_val, f"{exp.mean_improvement:.2f}" if exp.mean_improvement else "N/A", f"{exp.mean_percentile:.2f}" if exp.mean_percentile else "N/A", exp.n_improved, exp.n_degraded, exp.run_dir])


def print_ranking_table(rankings: List[Tuple[int, ExperimentRanking]], mode: str):
    """Print rankings as a formatted table."""
    print("\n" + "="*110)
    mode_labels = {"relative": "RELATIVE to baseline", "absolute_percentile": "ABSOLUTE PERCENTILE", "min_baseline": "RELATIVE to worst score", "n_improved": "# IMPROVED MARKERS"}
    print(f"EXPERIMENT RANKING BY {mode_labels[mode]}")
    print("="*110)
    if mode == "n_improved":
        print(f"{'Rank':<6} {'Experiment':<40} {'Improved':<12} {'Degraded':<12} {'Mean %ile':<12}")
        print("-"*110)
        for rank, exp in rankings[:20]:
            exp_short = exp.experiment_name[:37] + "..." if len(exp.experiment_name) > 40 else exp.experiment_name
            pct_str = f"{exp.mean_percentile:.1f}%" if exp.mean_percentile is not None else "N/A"
            print(f"{rank:<6} {exp_short:<40} {exp.n_improved:<12} {exp.n_degraded:<12} {pct_str:<12}")
    else:
        print(f"{'Rank':<6} {'Experiment':<40} {'Comparison':<12} {'↑/↓':<10} {'Percentile':<12}")
        print("-"*110)
        for rank, exp in rankings[:20]:
            exp_short = exp.experiment_name[:37] + "..." if len(exp.experiment_name) > 40 else exp.experiment_name
            comp_str = f"{exp.comparison_value:.1f}%" if exp.comparison_value is not None else "N/A"
            pct_str = f"{exp.mean_percentile:.1f}%" if exp.mean_percentile is not None else "N/A"
            improved_degraded = f"{exp.n_improved}/{exp.n_degraded}"
            print(f"{rank:<6} {exp_short:<40} {comp_str:<12} {improved_degraded:<10} {pct_str:<12}")
    print("="*110)


def move_to_obsolete(failed_dirs: List[str], runs_dir: str = "experiments/runs"):
    """Move failed experiment directories to obsolete folder."""
    if not failed_dirs:
        return
    obsolete_dir = Path(runs_dir) / "obsolete"
    obsolete_dir.mkdir(parents=True, exist_ok=True)
    print(f"\nMoving {len(failed_dirs)} failed experiments to obsolete folder...")
    for exp_dir in failed_dirs:
        exp_path = Path(exp_dir)
        target = obsolete_dir / exp_path.name
        if target.exists():
            logger.warning(f"Target already exists: {target}, skipping {exp_path.name}")
            continue
        try:
            shutil.move(str(exp_path), str(target))
            logger.info(f"Moved: {exp_path.name}")
        except Exception as e:
            logger.error(f"Failed to move {exp_path.name}: {e}")


def main(argv: Optional[List[str]] = None):
    parser = argparse.ArgumentParser(description="Batch validation and ranking of marker experiments", formatter_class=argparse.RawDescriptionHelpFormatter, epilog="Comparison Modes:\n  relative: Relative improvement vs baseline (requires --baseline-name)\n  absolute_percentile: Absolute percentile rank (default, no baseline needed)\n  min_baseline: Relative to worst-performing experiment (all values positive)\n  n_improved: Direct comparison by number of improved markers")
    parser.add_argument("--experiments", nargs="+", required=True, help="Experiment run directories (glob patterns supported)")
    parser.add_argument("--baseline-name", type=str, default=None, help="Baseline experiment name (required for 'relative' mode)")
    parser.add_argument("--output-dir", type=str, required=True, help="Output directory for batch results")
    parser.add_argument("--comparison-mode", type=str, choices=["relative", "absolute_percentile", "min_baseline", "n_improved"], default="absolute_percentile", help="Comparison mode (default: absolute_percentile)")
    parser.add_argument("--metric", type=str, choices=["mean_improvement", "mean_percentile", "n_improved"], default="mean_improvement", help="Metric for 'relative' mode (default: mean_improvement)")
    parser.add_argument("--move-to-obsolete", action="store_true", help="Move experiments with validation failures to obsolete folder (default: off)")
    args = parser.parse_args(argv)

    # baseline が指定されたら自動的に relative モードに切り替え
    if args.baseline_name:
        args.comparison_mode = "relative"

    # relative モードなのに baseline が指定されていない場合はエラー
    if args.comparison_mode == "relative" and not args.baseline_name:
        logger.error("--baseline-name is required for 'relative' comparison mode")
        sys.exit(1)
    exp_dirs = find_experiment_dirs(args.experiments)
    if not exp_dirs:
        logger.error("No experiment directories found")
        sys.exit(1)
    logger.info(f"Found {len(exp_dirs)} experiment directories")
    logger.info(f"Comparison mode: {args.comparison_mode}")
    if args.baseline_name:
        logger.info(f"Using baseline: {args.baseline_name}")
    logger.info(f"Metric: {args.metric}\n")
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    rankings = []
    failed_dirs = []
    for i, exp_dir in enumerate(exp_dirs, 1):
        exp_name = Path(exp_dir).name
        logger.info(f"[{i}/{len(exp_dirs)}] Processing {exp_name}...")
        temp_output = output_dir / exp_name / "temp"
        temp_output.mkdir(parents=True, exist_ok=True)
        results = run_validation(exp_dir, args.baseline_name or "dummy", str(temp_output))
        if results is None:
            logger.warning(f"Skipping {exp_name} (validation failed)")
            failed_dirs.append(exp_dir)
            continue
        mean_imp, mean_pct, n_improved, n_degraded = compute_experiment_stats(results)
        category_csv = temp_output / "category_statistics.csv"
        category_stats = parse_category_stats(str(category_csv)) if category_csv.exists() else {}
        ranking = ExperimentRanking(experiment_name=exp_name, run_dir=exp_dir, mean_improvement=mean_imp, mean_percentile=mean_pct, n_improved=n_improved, n_degraded=n_degraded, categories_summary=category_stats, raw_results=results)
        rankings.append(ranking)
        imp_str = f"{mean_imp:.1f}%" if mean_imp is not None else "N/A"
        pct_str = f"{mean_pct:.1f}%" if mean_pct is not None else "N/A"
        logger.info(f"  Mean improvement: {imp_str} | Percentile: {pct_str} | Improved: {n_improved}/{n_degraded}")
    if not rankings:
        logger.error("No valid experiments found")
        sys.exit(1)
    try:
        ranked = rank_experiments_by_mode(rankings, args.comparison_mode, args.baseline_name, args.metric)
    except ValueError as e:
        logger.error(f"Ranking error: {e}")
        sys.exit(1)
    csv_output = output_dir / "experiment_rankings.csv"
    write_ranking_csv(ranked, str(csv_output), args.comparison_mode)
    logger.info(f"Wrote: {csv_output}")
    json_output = output_dir / "experiment_rankings.json"
    with open(json_output, 'w') as f:
        json.dump({"timestamp": datetime.now().isoformat(), "comparison_mode": args.comparison_mode, "ranking_metric": args.metric, "baseline": args.baseline_name, "total_experiments": len(exp_dirs), "valid_experiments": len(rankings), "failed_experiments": len(failed_dirs), "experiments": [{"rank": rank, "name": r.experiment_name, "comparison_value": r.comparison_value, "mean_improvement": r.mean_improvement, "mean_percentile": r.mean_percentile, "n_improved": r.n_improved, "n_degraded": r.n_degraded, "categories": r.categories_summary} for rank, r in ranked]}, f, indent=2)
    logger.info(f"Wrote: {json_output}")
    print_ranking_table(ranked, args.comparison_mode)
    if ranked:
        top_rank, top_exp = ranked[0]
        print(f"\n🏆 Best experiment (by {args.comparison_mode}):")
        print(f"   {top_exp.experiment_name}")
        if args.comparison_mode == "n_improved":
            print(f"   Improved markers: {top_exp.n_improved}")
        elif args.comparison_mode == "absolute_percentile":
            pct_str = f"{top_exp.mean_percentile:.2f}%" if top_exp.mean_percentile is not None else "N/A"
            print(f"   Mean percentile: {pct_str}")
        else:
            comp_str = f"{top_exp.comparison_value:.2f}%" if top_exp.comparison_value is not None else "N/A"
            print(f"   Comparison value: {comp_str}")
        imp_str = f"{top_exp.mean_improvement:.2f}%" if top_exp.mean_improvement is not None else "N/A"
        print(f"   Mean improvement: {imp_str}")
        print(f"   Markers improved/degraded: {top_exp.n_improved}/{top_exp.n_degraded}")
    logger.info(f"\nValidation Summary:")
    logger.info(f"  Total experiments: {len(exp_dirs)}")
    logger.info(f"  Valid experiments: {len(rankings)}")
    logger.info(f"  Failed experiments: {len(failed_dirs)}")
    if failed_dirs and args.move_to_obsolete:
        move_to_obsolete(failed_dirs)
    elif failed_dirs:
        logger.info(f"\n{len(failed_dirs)} experiments failed validation.")
        logger.info(f"Use --move-to-obsolete flag to move them to obsolete folder.")


if __name__ == "__main__":
    main()
