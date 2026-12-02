#!/usr/bin/env python3
"""
Novel Marker Discovery Module
==============================

Systematically identifies and prioritizes novel candidate genes that emerge
from Neural ODE-OT analysis but are not in the established neuroplasticity
marker set.

This script:
1. Extracts top candidate genes from all experiments
2. Filters pseudogenes and non-coding RNA
3. Computes cross-experiment consistency
4. Ranks by biological plausibility
5. Generates prioritized candidate list

Usage:
    python novel_marker_discovery.py \
        --runs experiments/runs/exp_* \
        --output-dir experiments/analysis/novel_candidates/ \
        --top-n 100

Outputs:
    - novel_candidates_ranked.csv
    - cross_experiment_consistency.json
    - candidate_biological_features.json
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import glob
import csv
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple
from dataclasses import dataclass, asdict
from collections import defaultdict
import re


# ============================================================================
# Known Markers (to exclude from novel discovery)
# ============================================================================

KNOWN_MARKERS_FULL = {
    "BDNF", "NTRK2", "ARC", "EGR1", "FOS", "JUN", "NPAS4", "CAMK2A", "CAMK2B",
    "SYN1", "SYN2", "SYP", "DLG4", "HOMER1", "SHANK3", "GRIN1", "GRIA1", "GRIA2",
    "DCX", "NEUROD1", "SOX2", "RBFOX3", "MAP2", "STMN2", "TUBB3",
    "REST", "SIRT1", "FOXO3", "TP53", "HSPA1A", "DNAJB1", "TERT",
    "GFAP", "AIF1", "CX3CR1", "TREM2", "APOE", "CLU"
}

# Pseudogene patterns
PSEUDOGENE_PATTERNS = [
    r'^RP\d+-',      # RP11-, RP1-, etc.
    r'^RP\d+$',
    r'^RP\d+\.',
    r'^AC\d+',       # AC114567-type
    r'^AL\d+',       # AL-type pseudogenes
    r'^CTB-',        # CTB-type
    r'^CTD-',        # CTD-type
    r'^CTC-',        # CTC-type
    r'-AS\d*$',      # Antisense RNAs
    r'MIR\d+',       # microRNAs
    r'^SNORA',       # Small nucleolar RNAs
    r'^SNORD',
    r'^LINC',        # Long intergenic RNAs
    r'LOC\d+',       # LOC genes (often predicted)
]

# Non-coding RNA markers
NCRNA_PATTERNS = [
    r'^MIR',         # miRNAs
    r'^SNORA', r'^SNORD',  # snoRNAs
    r'^LINC',        # lincRNAs
    r'RNA\d+',       # Generic RNAs
    r'^RN7SL',       # 7SL RNAs
    r'HG$', r'-AS$', # lncRNA designations
]


# ============================================================================
# Data Structures
# ============================================================================

@dataclass
class NovelCandidate:
    """Represents a novel candidate gene."""
    gene_name: str
    appearances_in_top_n: int              # How many experiments appear in top N
    total_experiments: int                  # Total experiments analyzed
    mean_rank: Optional[float]              # Average rank across experiments
    best_rank: Optional[int]                # Best (lowest) rank found
    best_rank_percentile: Optional[float]
    trajectory_variance_mean: Optional[float]
    consistency_score: float                # Cross-experiment consistency (0-1)
    appears_in_sindy: int                   # How many experiments have it in ODE
    biological_plausibility_score: float    # (0-1)
    notes: str = ""


# ============================================================================
# Utility Functions
# ============================================================================

def is_pseudogene(gene_name: str) -> bool:
    """Check if gene name matches pseudogene patterns."""
    for pattern in PSEUDOGENE_PATTERNS:
        if re.search(pattern, gene_name, re.IGNORECASE):
            return True
    return False


def is_ncrna(gene_name: str) -> bool:
    """Check if gene name suggests non-coding RNA."""
    for pattern in NCRNA_PATTERNS:
        if re.search(pattern, gene_name, re.IGNORECASE):
            return True
    return False


def parse_summary_txt(summary_path: str) -> Dict[str, int]:
    """
    Parse summary.txt to extract known marker ranks.
    Returns dict: gene_name -> rank (integer)
    """
    ranks = {}
    try:
        with open(summary_path, 'r') as f:
            content = f.read()

        # Find "Target gene ranks" section
        if "Target gene ranks" not in content:
            return ranks

        section = content.split("Target gene ranks")[1]
        for line in section.split('\n'):
            match = re.match(r'\s*-\s+(\w+):\s+#(\d+)', line)
            if match:
                gene = match.group(1)
                rank = int(match.group(2))
                ranks[gene] = rank
    except Exception as e:
        print(f"Warning: Error parsing {summary_path}: {e}", file=sys.stderr)

    return ranks


def parse_top_genes(summary_path: str, max_genes: int = 50) -> List[Tuple[str, float]]:
    """
    Parse "Top N genes by trajectory variance" section from summary.txt
    Returns list of (gene_name, variance_score) tuples
    """
    genes = []
    try:
        with open(summary_path, 'r') as f:
            content = f.read()

        # Find section
        if "Top" not in content or "genes by trajectory" not in content:
            return genes

        lines = content.split('\n')
        start_idx = None
        for i, line in enumerate(lines):
            if "Top" in line and "genes by trajectory" in line:
                start_idx = i + 1
                break

        if start_idx is None:
            return genes

        # Parse lines
        for line in lines[start_idx:start_idx + max_genes + 5]:
            match = re.match(r'\d+\.\s+(\w+)\s+score=([\d.]+)', line.strip())
            if match:
                gene = match.group(1)
                score = float(match.group(2))
                genes.append((gene, score))

    except Exception as e:
        print(f"Warning: Error parsing {summary_path}: {e}", file=sys.stderr)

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
        print(f"Warning: Error loading {metrics_path}: {e}", file=sys.stderr)
        return {}


def find_run_dirs(patterns: List[str]) -> List[str]:
    """Expand glob patterns and return sorted experiment directories."""
    runs = []
    seen = set()
    for pattern in patterns:
        matches = glob.glob(pattern)
        for m in sorted(matches):
            if os.path.isdir(m) and m not in seen:
                runs.append(m)
                seen.add(m)
    return runs


def extract_sindy_genes(run_dir: str) -> Set[str]:
    """
    Extract genes appearing in SINDy equation files.
    Returns set of gene names.
    """
    genes = set()
    sindy_files = glob.glob(os.path.join(run_dir, "sindy_*.txt"))

    for sindy_file in sindy_files:
        try:
            with open(sindy_file, 'r') as f:
                content = f.read()
            # Extract gene names (parentheses denote genes in equations)
            matches = re.findall(r'\(([A-Za-z0-9._-]+)\)', content)
            genes.update(matches)
        except Exception as e:
            print(f"[STATUS: DEGRADED] Failed to read SINDy file {sindy_file}: {e}", file=sys.stderr)

    return genes


def compute_percentile_rank(rank: int, total_genes: int = 50000) -> float:
    """Convert rank to percentile (higher percentile = better rank)."""
    return 100.0 * (1.0 - (rank - 1) / total_genes)


# ============================================================================
# Analysis Functions
# ============================================================================

def extract_novel_candidates(run_dirs: List[str],
                            top_n: int = 100,
                            exclude_pseudogenes: bool = True,
                            exclude_ncrna: bool = True) -> Dict[str, List[Tuple[str, float]]]:
    """
    Extract top candidate genes from all experiments.
    Excludes known markers and (optionally) pseudogenes and ncRNAs.

    Returns:
        Dict mapping run_name -> list of (gene_name, variance_score) tuples
    """
    candidates = {}

    for run_dir in run_dirs:
        run_name = os.path.basename(run_dir.rstrip('/'))
        summary_path = os.path.join(run_dir, "summary.txt")

        if not os.path.exists(summary_path):
            continue

        # Get top genes
        top_genes = parse_top_genes(summary_path, max_genes=top_n)

        # Filter
        filtered = []
        for gene, score in top_genes:
            # Skip known markers
            if gene in KNOWN_MARKERS_FULL:
                continue
            # Skip pseudogenes
            if exclude_pseudogenes and is_pseudogene(gene):
                continue
            # Skip ncRNAs
            if exclude_ncrna and is_ncrna(gene):
                continue

            filtered.append((gene, score))

        candidates[run_name] = filtered[:top_n]

    return candidates


def compute_cross_experiment_consistency(all_candidates: Dict[str, List[Tuple[str, float]]],
                                        min_appearances: int = 1) -> Dict[str, NovelCandidate]:
    """
    Compute consistency metrics for novel candidates across experiments.

    Returns:
        Dict mapping gene_name -> NovelCandidate
    """
    # Collect all appearances
    gene_appearances: Dict[str, List[Tuple[int, float]]] = defaultdict(list)
    # Format: gene -> list of (rank, score) across all experiments

    for run_name, candidates in all_candidates.items():
        for rank_in_list, (gene, score) in enumerate(candidates, 1):
            gene_appearances[gene].append((rank_in_list, score))

    # Compute metrics
    results = {}
    total_exps = len(all_candidates)

    for gene, appearances in gene_appearances.items():
        if len(appearances) < min_appearances:
            continue

        n_appearances = len(appearances)
        consistency = n_appearances / total_exps  # How often it appears (0-1)

        # Average rank and score
        avg_rank = sum(r[0] for r in appearances) / len(appearances)
        best_rank = min(r[0] for r in appearances)
        avg_score = sum(r[1] for r in appearances) / len(appearances)

        # Percentile of best rank
        best_percentile = compute_percentile_rank(best_rank)

        # Compute biological plausibility (placeholder - will improve)
        # For now: higher appearance frequency + better average rank
        plausibility = (consistency * 0.6 +
                       (1 - min(avg_rank, 100) / 100) * 0.4)

        results[gene] = NovelCandidate(
            gene_name=gene,
            appearances_in_top_n=n_appearances,
            total_experiments=total_exps,
            mean_rank=avg_rank,
            best_rank=best_rank,
            best_rank_percentile=best_percentile,
            trajectory_variance_mean=avg_score,
            consistency_score=consistency,
            appears_in_sindy=0,  # Will be filled in later
            biological_plausibility_score=plausibility,
            notes=""
        )

    return results


def compute_sindy_presence(candidates: Dict[str, NovelCandidate],
                          run_dirs: List[str]):
    """
    Check how many experiments have each candidate in SINDy equations.
    Modifies candidates in-place to update appears_in_sindy field.
    """
    for run_dir in run_dirs:
        sindy_genes = extract_sindy_genes(run_dir)

        for gene_name, candidate in candidates.items():
            if gene_name in sindy_genes:
                candidate.appears_in_sindy += 1


def rank_candidates(candidates: Dict[str, NovelCandidate],
                   min_consistency: float = 0.0) -> List[NovelCandidate]:
    """
    Rank candidates by combined score.

    Ranking formula:
        score = consistency * 0.5 + percentile * 0.3 + (appears_in_sindy/total)*0.2

    Returns:
        Sorted list of NovelCandidate (best first)
    """
    scored = []

    for gene, candidate in candidates.items():
        if candidate.consistency_score < min_consistency:
            continue

        # Normalize appearances in SINDy (0-1 scale)
        sindy_norm = min(candidate.appears_in_sindy / 3, 1.0)  # 3 = reasonable max

        # Combined score
        score = (candidate.consistency_score * 0.5 +
                candidate.best_rank_percentile / 100 * 0.3 +
                sindy_norm * 0.2)

        candidate.biological_plausibility_score = score

        scored.append(candidate)

    # Sort by score (descending)
    scored.sort(key=lambda c: c.biological_plausibility_score, reverse=True)

    return scored


# ============================================================================
# Output Functions
# ============================================================================

def write_candidates_csv(candidates: List[NovelCandidate],
                        output_path: str):
    """Write ranked candidates to CSV."""
    with open(output_path, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow([
            'Rank',
            'Gene',
            'Appearances_in_Top_N',
            'Consistency_Score',
            'Mean_Rank',
            'Best_Rank',
            'Best_Rank_Percentile',
            'Mean_Trajectory_Variance',
            'In_SINDy_Equations',
            'Biological_Plausibility_Score',
            'Notes'
        ])

        for i, candidate in enumerate(candidates, 1):
            writer.writerow([
                i,
                candidate.gene_name,
                candidate.appearances_in_top_n,
                f"{candidate.consistency_score:.3f}",
                f"{candidate.mean_rank:.1f}" if candidate.mean_rank else "",
                candidate.best_rank or "",
                f"{candidate.best_rank_percentile:.2f}" if candidate.best_rank_percentile else "",
                f"{candidate.trajectory_variance_mean:.6f}" if candidate.trajectory_variance_mean else "",
                candidate.appears_in_sindy,
                f"{candidate.biological_plausibility_score:.3f}",
                candidate.notes
            ])


def write_candidates_json(candidates: List[NovelCandidate],
                         output_path: str):
    """Write candidates to JSON."""
    output = {
        "timestamp": __import__('datetime').datetime.now().isoformat(),
        "analysis_type": "novel_marker_discovery",
        "total_candidates": len(candidates),
        "candidates": [asdict(c) for c in candidates]
    }

    with open(output_path, 'w') as f:
        json.dump(output, f, indent=2)


def write_consistency_analysis(all_candidates: Dict[str, List[Tuple[str, float]]],
                              output_path: str):
    """Write cross-experiment consistency analysis."""
    consistency = defaultdict(list)

    for run_name, candidates in all_candidates.items():
        for rank, (gene, score) in enumerate(candidates, 1):
            consistency[gene].append({
                'run': run_name,
                'rank': rank,
                'score': score
            })

    # Convert to serializable format
    output = {
        "experiment_count": len(all_candidates),
        "consistency_by_gene": {}
    }

    for gene, appearances in consistency.items():
        if len(appearances) > 1:  # Only include genes appearing multiple times
            output["consistency_by_gene"][gene] = {
                "appearances": len(appearances),
                "details": appearances
            }

    with open(output_path, 'w') as f:
        json.dump(output, f, indent=2)


def print_summary_table(candidates: List[NovelCandidate], n_top: int = 20):
    """Print top candidates to stdout."""
    print("\n" + "="*100)
    print("TOP NOVEL MARKER CANDIDATES")
    print("="*100)

    print(f"\n{'Rank':<5} {'Gene':<20} {'Consistency':<12} {'Best Rank':<10} "
          f"{'SINDy':<6} {'Plausibility':<13}")
    print("-" * 100)

    for i, c in enumerate(candidates[:n_top], 1):
        print(f"{i:<5} {c.gene_name:<20} {c.consistency_score:<12.3f} "
              f"{c.best_rank:<10} {c.appears_in_sindy:<6} {c.biological_plausibility_score:<13.3f}")

    print("\n" + "="*100)


# ============================================================================
# Main
# ============================================================================

def main(argv: Optional[List[str]] = None):
    parser = argparse.ArgumentParser(
        description="Discover and prioritize novel candidate marker genes"
    )
    parser.add_argument(
        "--runs",
        nargs="+",
        required=True,
        help="Experiment run directories (glob patterns supported)"
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        required=True,
        help="Output directory for results"
    )
    parser.add_argument(
        "--top-n",
        type=int,
        default=100,
        help="Consider top N genes from each experiment"
    )
    parser.add_argument(
        "--min-appearances",
        type=int,
        default=1,
        help="Minimum number of experiments where gene must appear"
    )
    parser.add_argument(
        "--no-exclude-pseudogenes",
        action="store_true",
        help="Include pseudogenes in analysis"
    )
    parser.add_argument(
        "--no-exclude-ncrna",
        action="store_true",
        help="Include non-coding RNAs in analysis"
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Print verbose output"
    )

    args = parser.parse_args(argv)

    # Find experiments
    run_dirs = find_run_dirs(args.runs)
    if not run_dirs:
        print("Error: No run directories found", file=sys.stderr)
        sys.exit(1)

    if args.verbose:
        print(f"Found {len(run_dirs)} experiments")

    # Extract candidates
    print("Extracting novel candidates...")
    all_candidates = extract_novel_candidates(
        run_dirs,
        top_n=args.top_n,
        exclude_pseudogenes=not args.no_exclude_pseudogenes,
        exclude_ncrna=not args.no_exclude_ncrna
    )

    if args.verbose:
        total_unique = len(set(g for cands in all_candidates.values() for g, _ in cands))
        print(f"Found {total_unique} unique novel candidates")

    # Compute consistency
    print("Computing cross-experiment consistency...")
    candidates = compute_cross_experiment_consistency(
        all_candidates,
        min_appearances=args.min_appearances
    )

    # Check SINDy presence
    print("Checking SINDy equation appearances...")
    compute_sindy_presence(candidates, run_dirs)

    # Rank
    print("Ranking candidates...")
    ranked = rank_candidates(candidates)

    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)

    # Write outputs
    csv_path = os.path.join(args.output_dir, "novel_candidates_ranked.csv")
    write_candidates_csv(ranked, csv_path)
    print(f"Wrote CSV: {csv_path}")

    json_path = os.path.join(args.output_dir, "novel_candidates.json")
    write_candidates_json(ranked, json_path)
    print(f"Wrote JSON: {json_path}")

    consistency_path = os.path.join(args.output_dir, "cross_experiment_consistency.json")
    write_consistency_analysis(all_candidates, consistency_path)
    print(f"Wrote consistency analysis: {consistency_path}")

    # Print summary
    print_summary_table(ranked, n_top=30)


if __name__ == "__main__":
    main()
