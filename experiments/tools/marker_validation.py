#!/usr/bin/env python3
"""
Known Marker Validation Framework
==================================

This script validates that the Neural ODE-OT model captures known neurodevelopmental
biology by measuring how well-established neuroplasticity markers are ranked and
represented in the inferred trajectory models.

Usage:
    python marker_validation.py \
        --runs experiments/runs/exp_001_* experiments/runs/exp_027_* \
        --baseline-name exp_001_baseline \
        --output-dir experiments/analysis/marker_profiles/

Outputs:
    - known_markers_summary.csv
    - marker_rank_improvements.json
    - cluster_composition_analysis.json
    - marker_trajectories.json
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import glob
import csv
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Set
from dataclasses import dataclass, asdict
from collections import defaultdict
import re


# ============================================================================
# Data Structures
# ============================================================================

@dataclass
class KnownMarker:
    """Represents a known neuroplasticity marker gene."""
    gene_name: str
    category: str  # plasticity, synapse, development, aging_stress, glia_inflammation
    established_role: str


@dataclass
class MarkerRankInfo:
    """Gene ranking information from a single experiment."""
    gene_name: str
    rank: int
    trajectory_variance_score: Optional[float] = None
    cluster_id: Optional[int] = None


@dataclass
class MarkerValidationResult:
    """Validation result for a single marker."""
    gene_name: str
    category: str
    baseline_rank: Optional[int]
    baseline_percentile: Optional[float]
    best_rank: Optional[int]
    best_percentile: Optional[float]
    best_experiment: Optional[str]
    rank_improvement_pct: Optional[float]
    cluster_composition: Optional[Dict] = None


# ============================================================================
# Known Marker Database
# ============================================================================

KNOWN_MARKERS: List[KnownMarker] = [
    # Plasticity
    KnownMarker("BDNF", "plasticity", "Brain-derived neurotrophic factor; key signal for learning and memory"),
    KnownMarker("NTRK2", "plasticity", "BDNF receptor; tropomyosin receptor kinase B"),
    KnownMarker("ARC", "plasticity", "Activity-regulated cytoskeleton protein; immediate early gene"),
    KnownMarker("EGR1", "plasticity", "Early growth response 1; immediate early transcription factor"),
    KnownMarker("FOS", "plasticity", "Fos proto-oncogene; immediate early marker of neural activity"),
    KnownMarker("JUN", "plasticity", "Jun proto-oncogene; AP-1 complex component"),
    KnownMarker("NPAS4", "plasticity", "Neuronal PAS domain protein 4; activity-dependent transcription"),
    KnownMarker("CAMK2A", "plasticity", "Calcium/calmodulin-dependent protein kinase II alpha"),
    KnownMarker("CAMK2B", "plasticity", "Calcium/calmodulin-dependent protein kinase II beta"),

    # Synapse
    KnownMarker("SYN1", "synapse", "Synapsin 1; synaptic vesicle protein"),
    KnownMarker("SYN2", "synapse", "Synapsin 2; synaptic plasticity marker"),
    KnownMarker("SYP", "synapse", "Synaptophysin; synaptic vesicle marker"),
    KnownMarker("DLG4", "synapse", "PSD-95; core synaptic scaffolding protein"),
    KnownMarker("HOMER1", "synapse", "Homer homolog 1; scaffolding protein"),
    KnownMarker("SHANK3", "synapse", "SH3 and multiple ankyrin repeat domains 3"),
    KnownMarker("GRIN1", "synapse", "NMDA receptor subunit NR1"),
    KnownMarker("GRIA1", "synapse", "AMPA receptor subunit GluA1"),
    KnownMarker("GRIA2", "synapse", "AMPA receptor subunit GluA2"),

    # Development
    KnownMarker("DCX", "development", "Doublecortin; neuronal migration marker"),
    KnownMarker("NEUROD1", "development", "Neurogenic differentiation 1; neural differentiation"),
    KnownMarker("SOX2", "development", "SRY-box transcription factor 2; neural progenitor marker"),
    KnownMarker("RBFOX3", "development", "RNA binding fox-1 homolog 3; mature neuron marker"),
    KnownMarker("MAP2", "development", "Microtubule-associated protein 2; dendrite marker"),
    KnownMarker("STMN2", "development", "Stathmin-like 2; neurite outgrowth"),
    KnownMarker("TUBB3", "development", "Tubulin beta 3; neuronal tubulin"),

    # Aging/Stress
    KnownMarker("REST", "aging_stress", "RE1-silencing transcription factor; silences neural genes in non-neural cells"),
    KnownMarker("SIRT1", "aging_stress", "Sirtuin 1; stress response and longevity"),
    KnownMarker("FOXO3", "aging_stress", "Forkhead box O3; stress resistance"),
    KnownMarker("TP53", "aging_stress", "Tumor protein p53; cellular stress response"),
    KnownMarker("HSPA1A", "aging_stress", "Heat shock protein; stress response"),
    KnownMarker("DNAJB1", "aging_stress", "DnaJ homolog family B member 1; heat shock response"),
    KnownMarker("TERT", "aging_stress", "Telomerase reverse transcriptase; aging-related"),

    # Glia/Inflammation
    KnownMarker("GFAP", "glia_inflammation", "Glial fibrillary acidic protein; astrocyte marker"),
    KnownMarker("AIF1", "glia_inflammation", "Allograft inflammatory factor 1; microglial activation"),
    KnownMarker("CX3CR1", "glia_inflammation", "CX3C chemokine receptor 1; microglial migration"),
    KnownMarker("TREM2", "glia_inflammation", "Triggering receptor expressed on myeloid cells 2"),
    KnownMarker("APOE", "glia_inflammation", "Apolipoprotein E; neuroinflammation, Alzheimer's risk"),
    KnownMarker("CLU", "glia_inflammation", "Clusterin; stress response protein"),
]


# ============================================================================
# Utility Functions
# ============================================================================

def parse_summary_txt(summary_path: str) -> Dict[str, int]:
    """
    Parse summary.txt from an experiment run.
    Returns dict: gene_name -> rank (1-indexed)

    Format example:
        Target gene ranks
        plasticity:
          - BDNF: #19783
          - NTRK2: #12747
    """
    ranks = {}
    try:
        with open(summary_path, 'r') as f:
            content = f.read()

        # Find "Target gene ranks" section
        if "Target gene ranks" not in content:
            return ranks

        section = content.split("Target gene ranks")[1]
        # Extract lines with format: "- GENE: #RANK"
        for line in section.split('\n'):
            if re.match(r'\s*-\s+(\w+):\s+#(\d+)', line):
                match = re.match(r'\s*-\s+(\w+):\s+#(\d+)', line)
                if match:
                    gene = match.group(1)
                    rank = int(match.group(2))
                    ranks[gene] = rank
    except Exception as e:
        print(f"Warning: Error parsing {summary_path}: {e}", file=sys.stderr)

    return ranks


def parse_top_genes_txt(top_genes_path: str, n_genes: int = 50) -> List[Tuple[str, float]]:
    """
    Parse top genes list from summary.txt
    Format:
        Top 20 genes by trajectory variance
        01. SIRT3  score=0.066052
        02. ST3GAL3  score=0.057857

    Returns list of (gene_name, score) tuples
    """
    genes = []
    try:
        with open(top_genes_path, 'r') as f:
            content = f.read()

        if "Top" not in content or "genes by trajectory" not in content:
            return genes

        # Find the "Top ... genes" section
        section = content.split("genes by trajectory")[1] if "genes by trajectory" in content else ""

        for line in section.split('\n')[:n_genes+5]:  # Extra lines for safety
            # Match format: "01. GENENAME  score=0.123456"
            match = re.match(r'\d+\.\s+(\w+)\s+score=([\d.]+)', line.strip())
            if match:
                gene = match.group(1)
                score = float(match.group(2))
                genes.append((gene, score))
    except Exception as e:
        print(f"Warning: Error parsing {top_genes_path}: {e}", file=sys.stderr)

    return genes


def load_metrics_json(run_dir: str) -> Dict:
    """Load metrics.json from experiment run."""
    metrics_path = os.path.join(run_dir, "metrics.json")
    if not os.path.exists(metrics_path):
        return {}
    try:
        with open(metrics_path, 'r') as f:
            return json.load(f)
    except Exception as e:
        print(f"Warning: Error loading metrics from {metrics_path}: {e}", file=sys.stderr)
        return {}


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


# ============================================================================
# Analysis Functions
# ============================================================================

def extract_marker_ranks(run_dir: str) -> Dict[str, int]:
    """
    Extract known marker ranks from an experiment run.
    Returns dict: marker_gene_name -> rank
    """
    summary_path = os.path.join(run_dir, "summary.txt")
    if not os.path.exists(summary_path):
        return {}

    return parse_summary_txt(summary_path)


def compute_percentile_rank(rank: int, total_genes: int = 50000) -> float:
    """Convert rank to percentile (0-100, lower rank = higher percentile)."""
    return 100.0 * (1.0 - (rank - 1) / total_genes)


def compute_marker_rank_improvement(baseline_rank: Optional[int],
                                     best_rank: Optional[int]) -> Optional[float]:
    """
    Compute rank improvement percentage.
    Formula: (baseline_rank - best_rank) / baseline_rank * 100

    Returns:
        - Positive value: improvement (lower rank)
        - Negative value: degradation (higher rank)
        - None: if data unavailable
    """
    if baseline_rank is None or best_rank is None:
        return None
    if baseline_rank <= 0:
        return None

    improvement = (baseline_rank - best_rank) / baseline_rank * 100
    return improvement


def validate_known_markers(run_dirs: List[str],
                          baseline_dir: Optional[str] = None) -> Dict[str, MarkerValidationResult]:
    """
    Main validation analysis across experiments.

    Returns:
        Dict mapping marker_name -> MarkerValidationResult
    """
    results = {}

    # Load baseline
    baseline_ranks = {}
    if baseline_dir:
        baseline_ranks = extract_marker_ranks(baseline_dir)

    # Load all experiments
    all_experiment_ranks: Dict[str, Dict[str, int]] = {}
    for run_dir in run_dirs:
        run_name = os.path.basename(run_dir.rstrip('/'))
        ranks = extract_marker_ranks(run_dir)
        all_experiment_ranks[run_name] = ranks

    # For each known marker, find best and baseline ranks
    for marker in KNOWN_MARKERS:
        gene = marker.gene_name

        baseline_rank = baseline_ranks.get(gene)
        baseline_pct = compute_percentile_rank(baseline_rank) if baseline_rank else None

        # Find best rank across all experiments
        best_rank = None
        best_experiment = None
        for exp_name, ranks in all_experiment_ranks.items():
            rank = ranks.get(gene)
            if rank:
                if best_rank is None or rank < best_rank:
                    best_rank = rank
                    best_experiment = exp_name

        best_pct = compute_percentile_rank(best_rank) if best_rank else None

        improvement = compute_marker_rank_improvement(baseline_rank, best_rank)

        results[gene] = MarkerValidationResult(
            gene_name=gene,
            category=marker.category,
            baseline_rank=baseline_rank,
            baseline_percentile=baseline_pct,
            best_rank=best_rank,
            best_percentile=best_pct,
            best_experiment=best_experiment,
            rank_improvement_pct=improvement
        )

    return results


def compute_category_statistics(results: Dict[str, MarkerValidationResult]) -> Dict[str, Dict]:
    """Compute statistics for each marker category."""
    stats = {}

    for category in set(m.category for m in KNOWN_MARKERS):
        markers_in_cat = [m.gene_name for m in KNOWN_MARKERS if m.category == category]
        cat_results = [results[g] for g in markers_in_cat if g in results]

        # Compute statistics
        improvements = [r.rank_improvement_pct for r in cat_results
                       if r.rank_improvement_pct is not None]
        best_percentiles = [r.best_percentile for r in cat_results
                           if r.best_percentile is not None]

        stats[category] = {
            "n_markers": len(markers_in_cat),
            "mean_improvement_pct": sum(improvements) / len(improvements) if improvements else None,
            "median_improvement_pct": sorted(improvements)[len(improvements)//2] if improvements else None,
            "mean_best_percentile": sum(best_percentiles) / len(best_percentiles) if best_percentiles else None,
            "n_improved": sum(1 for i in improvements if i > 0),
            "n_degraded": sum(1 for i in improvements if i < 0),
        }

    return stats


# ============================================================================
# Output Functions
# ============================================================================

def write_summary_csv(results: Dict[str, MarkerValidationResult], output_path: str):
    """Write validation results to CSV."""
    with open(output_path, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow([
            'Gene', 'Category',
            'Baseline_Rank', 'Baseline_Percentile',
            'Best_Rank', 'Best_Percentile', 'Best_Experiment',
            'Rank_Improvement_Pct'
        ])

        # Sort by category then by improvement
        sorted_results = sorted(
            results.values(),
            key=lambda r: (r.category, r.rank_improvement_pct or -999),
            reverse=True
        )

        for r in sorted_results:
            writer.writerow([
                r.gene_name,
                r.category,
                r.baseline_rank or '',
                f"{r.baseline_percentile:.2f}" if r.baseline_percentile else '',
                r.best_rank or '',
                f"{r.best_percentile:.2f}" if r.best_percentile else '',
                r.best_experiment or '',
                f"{r.rank_improvement_pct:.2f}" if r.rank_improvement_pct else ''
            ])


def write_json_results(results: Dict[str, MarkerValidationResult],
                      stats: Dict[str, Dict],
                      output_path: str):
    """Write detailed results to JSON."""
    output = {
        "timestamp": __import__('datetime').datetime.now().isoformat(),
        "analysis_type": "known_marker_validation",
        "total_markers": len(results),
        "results_by_gene": {
            gene: asdict(result) for gene, result in results.items()
        },
        "statistics_by_category": stats
    }

    with open(output_path, 'w') as f:
        json.dump(output, f, indent=2)


def write_category_csv(results: Dict[str, MarkerValidationResult],
                      output_path: str):
    """Write category-level summary."""
    stats = compute_category_statistics(results)

    with open(output_path, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow([
            'Category',
            'N_Markers',
            'Mean_Improvement_Pct',
            'Median_Improvement_Pct',
            'Mean_Best_Percentile',
            'N_Improved',
            'N_Degraded'
        ])

        for category in sorted(stats.keys()):
            s = stats[category]
            writer.writerow([
                category,
                s['n_markers'],
                f"{s['mean_improvement_pct']:.2f}" if s['mean_improvement_pct'] else '',
                f"{s['median_improvement_pct']:.2f}" if s['median_improvement_pct'] else '',
                f"{s['mean_best_percentile']:.2f}" if s['mean_best_percentile'] else '',
                s['n_improved'],
                s['n_degraded']
            ])


def print_summary_table(results: Dict[str, MarkerValidationResult]):
    """Print summary table to stdout."""
    stats = compute_category_statistics(results)

    print("\n" + "="*80)
    print("KNOWN MARKER VALIDATION SUMMARY")
    print("="*80)

    for category in sorted(stats.keys()):
        s = stats[category]
        print(f"\n{category.upper().replace('_', ' ')}")
        print("-" * 40)
        print(f"  Markers: {s['n_markers']}")
        print(f"  Mean improvement: {s['mean_improvement_pct']:.1f}%")
        print(f"  Improved / Degraded: {s['n_improved']} / {s['n_degraded']}")
        print(f"  Mean best percentile: {s['mean_best_percentile']:.2f}%")

    print("\n" + "="*80)


# ============================================================================
# Main
# ============================================================================

def main(argv: Optional[List[str]] = None):
    parser = argparse.ArgumentParser(
        description="Validate known neuroplasticity markers in Neural ODE-OT results"
    )
    parser.add_argument(
        "--runs",
        nargs="+",
        required=True,
        help="Experiment run directories (glob patterns supported)"
    )
    parser.add_argument(
        "--baseline-name",
        type=str,
        default="exp_001_baseline",
        help="Baseline experiment name pattern to identify"
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        required=True,
        help="Output directory for results"
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Print verbose output"
    )

    args = parser.parse_args(argv)

    # Find run directories
    run_dirs = find_run_dirs(args.runs)
    if not run_dirs:
        print("Error: No run directories found", file=sys.stderr)
        sys.exit(1)

    if args.verbose:
        print(f"Found {len(run_dirs)} experiment runs")
        for d in run_dirs[:5]:
            print(f"  - {os.path.basename(d)}")
        if len(run_dirs) > 5:
            print(f"  ... and {len(run_dirs) - 5} more")

    # Find baseline
    baseline_dir = None
    for d in run_dirs:
        if args.baseline_name in os.path.basename(d):
            baseline_dir = d
            if args.verbose:
                print(f"Using baseline: {os.path.basename(d)}")
            break

    # Run validation
    results = validate_known_markers(run_dirs, baseline_dir)

    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)

    # Write outputs
    stats = compute_category_statistics(results)

    csv_path = os.path.join(args.output_dir, "known_markers_summary.csv")
    write_summary_csv(results, csv_path)
    print(f"Wrote summary CSV: {csv_path}")

    json_path = os.path.join(args.output_dir, "marker_validation_results.json")
    write_json_results(results, stats, json_path)
    print(f"Wrote JSON results: {json_path}")

    category_csv_path = os.path.join(args.output_dir, "category_statistics.csv")
    write_category_csv(results, category_csv_path)
    print(f"Wrote category statistics: {category_csv_path}")

    # Print summary
    print_summary_table(results)


if __name__ == "__main__":
    main()
