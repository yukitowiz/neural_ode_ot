#!/usr/bin/env python3
"""
Known Marker Validation Framework v2 - with Data Quality Checks

Comprehensive validation of known neuroplasticity markers with robust data validation.
Automatically detects and excludes incomplete or malformed experiments.

Usage:
    python marker_validation_v2.py \
        --runs experiments/runs/exp_* \
        --baseline-name exp_001_baseline \
        --output-dir experiments/analysis/marker_profiles/ \
        --verbose

Features:
    - Data quality assessment before analysis
    - Automatic exclusion of incomplete experiments
    - Detailed quality reports
    - Graceful handling of None values
    - Per-experiment validation logging
"""

from __future__ import annotations

import argparse
import csv
import glob
import json
import logging
import os
import re
import sys
from collections import defaultdict
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

# Setup logging
logging.basicConfig(level=logging.INFO, format="%(levelname)-8s: %(message)s")
logger = logging.getLogger(__name__)


# ============================================================================
# Known Marker Definitions
# ============================================================================

KNOWN_MARKERS: Dict[str, List[str]] = {
    "plasticity": [
        "BDNF",
        "NTRK2",
        "ARC",
        "EGR1",
        "FOS",
        "JUN",
        "NPAS4",
        "CAMK2A",
        "CAMK2B",
    ],
    "synapse": [
        "SYN1",
        "SYN2",
        "SYP",
        "DLG4",
        "HOMER1",
        "SHANK3",
        "GRIN1",
        "GRIA1",
        "GRIA2",
    ],
    "development": ["DCX", "NEUROD1", "SOX2", "RBFOX3", "MAP2", "STMN2", "TUBB3"],
    "aging_stress": ["REST", "SIRT1", "FOXO3", "TP53", "HSPA1A", "DNAJB1", "TERT"],
    "glia_inflammation": ["GFAP", "AIF1", "CX3CR1", "TREM2", "APOE", "CLU"],
}

ALL_KNOWN_MARKERS: Set[str] = set()
for genes in KNOWN_MARKERS.values():
    ALL_KNOWN_MARKERS.update(genes)

TOTAL_GENES_GENOME = 50000  # Approximate total genes for percentile calculation


# ============================================================================
# Data Quality Assessment
# ============================================================================


@dataclass
class DataQualityReport:
    """Data quality assessment for an experiment."""

    experiment_name: str
    summary_file_exists: bool = False
    file_size_bytes: int = 0
    total_genes_found: int = 0
    known_markers_found: int = 0
    known_markers_missing: List[str] = None
    rank_format_valid: bool = False
    rank_range_valid: bool = False
    issues: List[str] = None
    warnings: List[str] = None
    is_usable: bool = False

    def __post_init__(self):
        if self.known_markers_missing is None:
            self.known_markers_missing = []
        if self.issues is None:
            self.issues = []
        if self.warnings is None:
            self.warnings = []


class DataValidator:
    """Validates experiment data quality."""

    MIN_FILE_SIZE = 500  # bytes
    MIN_KNOWN_MARKERS = 10  # At least 10/37 known markers
    MIN_TOTAL_GENES = 100  # At least 100 genes found

    def __init__(self):
        self.quality_reports: Dict[str, DataQualityReport] = {}

    def validate_experiment(
        self, run_dir: str
    ) -> Tuple[DataQualityReport, Optional[Dict[str, int]]]:
        """
        Validate a single experiment and attempt to parse ranks.

        Returns:
            (DataQualityReport, ranks_dict or None)
        """
        exp_name = os.path.basename(run_dir.rstrip("/"))
        report = DataQualityReport(experiment_name=exp_name)
        ranks = None

        summary_path = os.path.join(run_dir, "summary.txt")

        # Check file existence
        if not os.path.exists(summary_path):
            report.issues.append(f"summary.txt not found")
            self.quality_reports[exp_name] = report
            return report, None

        report.summary_file_exists = True
        report.file_size_bytes = os.path.getsize(summary_path)

        # Check file size
        if report.file_size_bytes < self.MIN_FILE_SIZE:
            report.issues.append(
                f"summary.txt too small ({report.file_size_bytes} bytes, "
                f"min: {self.MIN_FILE_SIZE})"
            )
            self.quality_reports[exp_name] = report
            return report, None

        # Try to parse ranks
        try:
            ranks = self._parse_summary(summary_path)
        except Exception as e:
            print(f"[STATUS: DEGRADED] Failed to parse {summary_path}: {e}", file=sys.stderr)
            report.issues.append(f"Failed to parse summary.txt: {str(e)[:100]}")
            self.quality_reports[exp_name] = report
            return report, None

        if not ranks:
            report.issues.append("No gene ranks could be extracted")
            self.quality_reports[exp_name] = report
            return report, None

        report.rank_format_valid = True
        report.total_genes_found = len(ranks)

        # Check for known markers
        found_markers = set(ranks.keys()) & ALL_KNOWN_MARKERS
        report.known_markers_found = len(found_markers)
        report.known_markers_missing = sorted(list(ALL_KNOWN_MARKERS - found_markers))

        # Quality checks
        if report.known_markers_found < self.MIN_KNOWN_MARKERS:
            report.issues.append(
                f"Too few known markers found ({report.known_markers_found}/{len(ALL_KNOWN_MARKERS)})"
            )

        if report.total_genes_found < self.MIN_TOTAL_GENES:
            report.warnings.append(
                f"Only {report.total_genes_found} genes found (expected > {self.MIN_TOTAL_GENES})"
            )

        # Check rank values validity
        rank_values = list(ranks.values())
        if rank_values:
            min_rank = min(rank_values)
            max_rank = max(rank_values)

            if min_rank < 1:
                report.issues.append(f"Invalid rank found: {min_rank} (must be >= 1)")

            if max_rank > TOTAL_GENES_GENOME + 10000:
                report.warnings.append(f"Unusually high max rank: {max_rank}")

            report.rank_range_valid = (
                min_rank >= 1 and max_rank <= TOTAL_GENES_GENOME + 10000
            )

        # Final usability determination
        report.is_usable = (
            report.summary_file_exists
            and report.rank_format_valid
            and report.known_markers_found >= self.MIN_KNOWN_MARKERS
            and len(report.issues) == 0
        )

        self.quality_reports[exp_name] = report
        return report, ranks

    def _parse_summary(self, summary_path: str) -> Dict[str, int]:
        """Parse summary.txt and extract gene ranks."""
        ranks = {}

        with open(summary_path, "r") as f:
            lines = f.readlines()

        # Look for "Target gene ranks" section
        start_idx = None
        for i, line in enumerate(lines):
            if "Target gene ranks" in line:
                start_idx = i + 1
                break

        if start_idx is None:
            return ranks

        # Parse lines with format: "  - GENE: #12345"
        for line in lines[start_idx:]:
            if not line.strip():
                continue
            if line.startswith(("Top", "Cluster", "===", "---")):
                break

            # Match pattern: "  - GENE: #12345"
            match = re.match(r"\s*-\s+(\w+):\s+#(\d+)", line)
            if match:
                gene = match.group(1)
                try:
                    rank = int(match.group(2))
                    if 1 <= rank <= TOTAL_GENES_GENOME + 10000:
                        ranks[gene] = rank
                except ValueError:  # NO-SILENT-FALLBACK-EXEMPT: benign integer-parse guard skipping malformed rank lines
                    continue

        return ranks

    def generate_report(self, output_dir: str):
        """Generate data quality report."""
        os.makedirs(output_dir, exist_ok=True)

        report_data = {
            "timestamp": datetime.now().isoformat(),
            "total_experiments": len(self.quality_reports),
            "usable_experiments": sum(
                1 for r in self.quality_reports.values() if r.is_usable
            ),
            "experiments": {},
        }

        for exp_name, report in self.quality_reports.items():
            report_data["experiments"][exp_name] = {
                "summary_file_exists": report.summary_file_exists,
                "file_size_bytes": report.file_size_bytes,
                "total_genes_found": report.total_genes_found,
                "known_markers_found": report.known_markers_found,
                "rank_format_valid": report.rank_format_valid,
                "is_usable": report.is_usable,
                "issues": report.issues,
                "warnings": report.warnings,
            }

        output_path = os.path.join(output_dir, "data_quality_report.json")
        with open(output_path, "w") as f:
            json.dump(report_data, f, indent=2)

        return output_path


# ============================================================================
# Marker Validation
# ============================================================================


@dataclass
class MarkerValidationResult:
    """Validation result for a single marker."""

    gene_name: str
    category: str
    baseline_rank: Optional[int] = None
    baseline_percentile: Optional[float] = None
    best_rank: Optional[int] = None
    best_percentile: Optional[float] = None
    best_experiment: Optional[str] = None
    rank_improvement_pct: Optional[float] = None


def compute_percentile_rank(rank: int, total_genes: int = TOTAL_GENES_GENOME) -> float:
    """Convert rank to percentile (higher percentile = better rank)."""
    if rank < 1:
        return 0.0
    return 100.0 * (1.0 - (rank - 1) / total_genes)


def compute_marker_rank_improvement(
    baseline_rank: Optional[int], best_rank: Optional[int]
) -> Optional[float]:
    """
    Compute rank improvement percentage.
    Returns None if data unavailable.
    """
    if baseline_rank is None or best_rank is None or baseline_rank <= 0:
        return None

    improvement = (baseline_rank - best_rank) / baseline_rank * 100
    return improvement


def validate_known_markers(
    run_dirs: List[str],
    baseline_dir: Optional[str] = None,
    validator: Optional[DataValidator] = None,
) -> Dict[str, MarkerValidationResult]:
    """Validate known markers across experiments."""

    if validator is None:
        validator = DataValidator()

    results = {}

    # Load baseline
    baseline_ranks = {}
    if baseline_dir:
        _, baseline_ranks = validator.validate_experiment(baseline_dir)
        if baseline_ranks is None:
            logger.warning(f"Could not load baseline from {baseline_dir}")

    # Load all valid experiments
    experiment_ranks: Dict[str, Dict[str, int]] = {}
    for run_dir in run_dirs:
        report, ranks = validator.validate_experiment(run_dir)

        if not report.is_usable:
            logger.debug(
                f"Skipping {report.experiment_name}: {', '.join(report.issues[:1])}"
            )
            continue

        exp_name = os.path.basename(run_dir.rstrip("/"))
        experiment_ranks[exp_name] = ranks

    logger.info(f"Using {len(experiment_ranks)} valid experiments for analysis")

    # For each known marker, compute metrics
    for marker in ALL_KNOWN_MARKERS:
        # Get baseline rank
        baseline_rank = baseline_ranks.get(marker) if baseline_ranks else None
        baseline_pct = compute_percentile_rank(baseline_rank) if baseline_rank else None

        # Find best rank across all experiments
        best_rank = None
        best_experiment = None
        for exp_name, ranks in experiment_ranks.items():
            rank = ranks.get(marker)
            if rank:
                if best_rank is None or rank < best_rank:
                    best_rank = rank
                    best_experiment = exp_name

        best_pct = compute_percentile_rank(best_rank) if best_rank else None
        improvement = compute_marker_rank_improvement(baseline_rank, best_rank)

        # Determine category
        category = None
        for cat, genes in KNOWN_MARKERS.items():
            if marker in genes:
                category = cat
                break

        results[marker] = MarkerValidationResult(
            gene_name=marker,
            category=category or "unknown",
            baseline_rank=baseline_rank,
            baseline_percentile=baseline_pct,
            best_rank=best_rank,
            best_percentile=best_pct,
            best_experiment=best_experiment,
            rank_improvement_pct=improvement,
        )

    return results


def compute_category_statistics(
    results: Dict[str, MarkerValidationResult],
) -> Dict[str, Dict]:
    """Compute statistics for each marker category."""
    stats = {}

    for category in KNOWN_MARKERS.keys():
        markers_in_cat = [m for m in results.values() if m.category == category]

        # Compute statistics
        improvements = [
            r.rank_improvement_pct
            for r in markers_in_cat
            if r.rank_improvement_pct is not None
        ]
        best_percentiles = [
            r.best_percentile for r in markers_in_cat if r.best_percentile is not None
        ]

        stats[category] = {
            "n_markers": len(markers_in_cat),
            "mean_improvement_pct": (
                sum(improvements) / len(improvements) if improvements else None
            ),
            "median_improvement_pct": (
                sorted(improvements)[len(improvements) // 2] if improvements else None
            ),
            "mean_best_percentile": (
                sum(best_percentiles) / len(best_percentiles)
                if best_percentiles
                else None
            ),
            "n_improved": sum(1 for i in improvements if i > 0),
            "n_degraded": sum(1 for i in improvements if i < 0),
            "n_unchanged": sum(1 for i in improvements if i == 0),
        }

    return stats


# ============================================================================
# Output Functions
# ============================================================================


def write_summary_csv(results: Dict[str, MarkerValidationResult], output_path: str):
    """Write validation results to CSV."""
    with open(output_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "Gene",
                "Category",
                "Baseline_Rank",
                "Baseline_Percentile",
                "Best_Rank",
                "Best_Percentile",
                "Best_Experiment",
                "Rank_Improvement_Pct",
            ]
        )

        sorted_results = sorted(
            results.values(),
            key=lambda r: (r.category, r.rank_improvement_pct or -999),
            reverse=True,
        )

        for r in sorted_results:
            writer.writerow(
                [
                    r.gene_name,
                    r.category,
                    r.baseline_rank or "",
                    f"{r.baseline_percentile:.2f}" if r.baseline_percentile else "",
                    r.best_rank or "",
                    f"{r.best_percentile:.2f}" if r.best_percentile else "",
                    r.best_experiment or "",
                    f"{r.rank_improvement_pct:.2f}" if r.rank_improvement_pct else "",
                ]
            )


def write_json_results(
    results: Dict[str, MarkerValidationResult],
    stats: Dict[str, Dict],
    quality_reports: Dict[str, DataQualityReport],
    output_path: str,
):
    """Write detailed results to JSON."""
    output = {
        "timestamp": datetime.now().isoformat(),
        "analysis_type": "known_marker_validation_v2",
        "total_markers": len(results),
        "results_by_gene": {
            gene: {
                "category": result.category,
                "baseline_rank": result.baseline_rank,
                "baseline_percentile": result.baseline_percentile,
                "best_rank": result.best_rank,
                "best_percentile": result.best_percentile,
                "best_experiment": result.best_experiment,
                "rank_improvement_pct": result.rank_improvement_pct,
            }
            for gene, result in results.items()
        },
        "statistics_by_category": stats,
        "data_quality_summary": {
            "total_experiments_evaluated": len(quality_reports),
            "usable_experiments": sum(
                1 for r in quality_reports.values() if r.is_usable
            ),
            "excluded_experiments": sum(
                1 for r in quality_reports.values() if not r.is_usable
            ),
        },
    }

    with open(output_path, "w") as f:
        json.dump(output, f, indent=2)


def write_category_csv(stats: Dict[str, Dict], output_path: str):
    """Write category-level summary."""
    with open(output_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "Category",
                "N_Markers",
                "Mean_Improvement_Pct",
                "Median_Improvement_Pct",
                "Mean_Best_Percentile",
                "N_Improved",
                "N_Degraded",
                "N_Unchanged",
            ]
        )

        for category in sorted(stats.keys()):
            s = stats[category]
            writer.writerow(
                [
                    category,
                    s["n_markers"],
                    f"{s['mean_improvement_pct']:.2f}"
                    if s["mean_improvement_pct"] is not None
                    else "N/A",
                    f"{s['median_improvement_pct']:.2f}"
                    if s["median_improvement_pct"] is not None
                    else "N/A",
                    f"{s['mean_best_percentile']:.2f}"
                    if s["mean_best_percentile"] is not None
                    else "N/A",
                    s["n_improved"],
                    s["n_degraded"],
                    s["n_unchanged"],
                ]
            )


def print_summary_table(
    results: Dict[str, MarkerValidationResult], stats: Dict[str, Dict]
):
    """Print summary table to stdout."""
    print("\n" + "=" * 80)
    print("KNOWN MARKER VALIDATION SUMMARY")
    print("=" * 80)

    for category in sorted(stats.keys()):
        s = stats[category]
        print(f"\n{category.upper().replace('_', ' ')}")
        print("-" * 40)
        print(f"  Markers: {s['n_markers']}")

        if s["mean_improvement_pct"] is not None:
            print(f"  Mean improvement: {s['mean_improvement_pct']:.1f}%")
        else:
            print(f"  Mean improvement: N/A")

        print(
            f"  Improved / Degraded / Unchanged: {s['n_improved']} / {s['n_degraded']} / {s['n_unchanged']}"
        )

        if s["mean_best_percentile"] is not None:
            print(f"  Mean best percentile: {s['mean_best_percentile']:.2f}%")
        else:
            print(f"  Mean best percentile: N/A")

    print("\n" + "=" * 80)


# ============================================================================
# Main
# ============================================================================


def find_run_dirs(patterns: List[str]) -> List[str]:
    """Expand glob patterns and return sorted list of experiment directories."""
    runs = []
    seen = set()
    for pattern in patterns:
        matches = glob.glob(pattern)
        for m in sorted(matches):
            if os.path.isdir(m) and m not in seen:
                runs.append(m)
                seen.add(m)
    return runs


def main(argv: Optional[List[str]] = None):
    parser = argparse.ArgumentParser(
        description="Validate known neuroplasticity markers (v2 with data quality checks)"
    )
    parser.add_argument(
        "--runs",
        nargs="+",
        required=True,
        help="Experiment run directories (glob patterns supported)",
    )
    parser.add_argument(
        "--baseline-name",
        type=str,
        default="exp_001_baseline",
        help="Baseline experiment name pattern to identify",
    )
    parser.add_argument(
        "--output-dir", type=str, required=True, help="Output directory for results"
    )
    parser.add_argument("--verbose", action="store_true", help="Print verbose output")

    args = parser.parse_args(argv)

    # Find run directories
    run_dirs = find_run_dirs(args.runs)
    if not run_dirs:
        logger.error("No run directories found")
        sys.exit(1)

    logger.info(f"Found {len(run_dirs)} experiment directories")

    # Create validator and validate all experiments
    validator = DataValidator()
    usable_runs = []

    logger.info("\nValidating data quality...\n")
    for run_dir in run_dirs:
        report, _ = validator.validate_experiment(run_dir)
        if report.is_usable:
            usable_runs.append(run_dir)
            status = "✓"
        else:
            status = "✗"

        logger.info(
            f"{status} {report.experiment_name:50s} "
            f"[{report.known_markers_found}/{len(ALL_KNOWN_MARKERS)} markers]"
        )

        if report.issues:
            for issue in report.issues:
                logger.warning(f"   └─ {issue}")
        if report.warnings and args.verbose:
            for warning in report.warnings:
                logger.warning(f"   └─ {warning}")

    logger.info(f"\n✓ {len(usable_runs)}/{len(run_dirs)} experiments are usable\n")

    # Find baseline independently in experiments/runs directory
    baseline_dir = None
    baseline_pattern = os.path.join("experiments/runs", args.baseline_name + "*")
    baseline_matches = glob.glob(baseline_pattern)

    if baseline_matches:
        # Try to find a usable baseline from matching directories
        for baseline_candidate in sorted(baseline_matches):
            if os.path.isdir(baseline_candidate):
                # Validate the baseline
                report, _ = validator.validate_experiment(baseline_candidate)
                if report.is_usable:
                    baseline_dir = baseline_candidate
                    logger.info(f"Using baseline: {os.path.basename(baseline_dir)}\n")
                    break
                else:
                    if args.verbose:
                        logger.warning(
                            f"Baseline candidate {os.path.basename(baseline_candidate)} is not usable"
                        )

    if not baseline_dir:
        if baseline_matches:
            logger.warning(
                "No usable baseline found - using first usable experiment from analysis set"
            )
        else:
            logger.warning(
                "Baseline experiment not found - using first usable experiment from analysis set"
            )
        if usable_runs:
            baseline_dir = usable_runs[0]

    # Run validation
    results = validate_known_markers(usable_runs, baseline_dir, validator)
    stats = compute_category_statistics(results)

    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)

    # Write outputs
    csv_path = os.path.join(args.output_dir, "known_markers_summary.csv")
    write_summary_csv(results, csv_path)
    logger.info(f"Wrote: {csv_path}")

    json_path = os.path.join(args.output_dir, "marker_validation_results.json")
    write_json_results(results, stats, validator.quality_reports, json_path)
    logger.info(f"Wrote: {json_path}")

    category_csv_path = os.path.join(args.output_dir, "category_statistics.csv")
    write_category_csv(stats, category_csv_path)
    logger.info(f"Wrote: {category_csv_path}")

    # Write quality report
    quality_report_path = os.path.join(args.output_dir, "data_quality_report.json")
    validator.generate_report(args.output_dir)
    logger.info(f"Wrote: {quality_report_path}")

    # Print summary
    print_summary_table(results, stats)


if __name__ == "__main__":
    main()
