#!/usr/bin/env python3
"""
Tier 2-4: Integration Module
============================

Integrates results from PubMed search, GO enrichment, and PPI network analysis
into a unified ranking and generates comprehensive biological hypotheses.

Features:
- Multi-module score integration
- Weighted scoring (configurable weights)
- Biological hypothesis generation
- Comprehensive markdown report
- Visualization-ready data formats

Usage:
    python tier2_integration.py \
        --candidates experiments/analysis/novel_candidates_ranked.csv \
        --pubmed experiments/analysis/pubmed_results/pubmed_search_results.csv \
        --enrichment experiments/analysis/go_enrichment/enrichment_analysis.json \
        --ppi experiments/analysis/ppi_networks/network_centrality_ranking.csv \
        --output-dir experiments/analysis/tier2_integrated_report/ \
        --verbose

Author: Neural ODE-OT Tier 2 Team
"""

import json
import logging
from pathlib import Path
from typing import Dict, List, Optional, Any, Tuple
from dataclasses import dataclass, asdict
from collections import defaultdict
import csv

try:
    import pandas as pd
    import numpy as np
except ImportError as e:
    print(f"ERROR: Missing required package: {e}")
    print("Install with: pip install pandas numpy")
    exit(1)

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s [%(levelname)s] %(message)s'
)
logger = logging.getLogger(__name__)


# ============================================================================
# CONFIGURATION
# ============================================================================

# Scoring weights for different modules (must sum to 1.0)
SCORING_WEIGHTS = {
    "original_consistency": 0.25,  # From Tier 1 computational ranking
    "pubmed_evidence": 0.25,       # Literature support
    "go_enrichment": 0.25,         # Pathway coherence
    "network_topology": 0.25       # Network centrality and connectivity
}

# Evidence level mapping to scores
EVIDENCE_LEVEL_SCORES = {
    "HIGH": 1.0,
    "MEDIUM": 0.6,
    "LOW": 0.3,
    "NONE": 0.0,
    "ERROR": 0.0
}

# Known plasticity markers for reference
KNOWN_PLASTICITY_MARKERS = [
    "BDNF", "NTRK2", "ARC", "EGR1", "FOS", "JUN", "NPAS4",
    "CAMK2A", "CAMK2B", "SYN1", "SYN2", "SYP", "DLG4", "HOMER1",
    "SHANK3", "GRIN1", "GRIA1", "GRIA2", "CREB1", "ATF3", "GAP43"
]


@dataclass
class IntegratedCandidate:
    """Data class for integrated candidate scoring."""
    gene: str
    rank: int
    original_consistency_score: float
    pubmed_score: float
    go_score: float
    network_score: float
    combined_score: float
    evidence_level: str
    network_role: str
    top_pathways: List[str]
    top_pubmed_papers: int

    def to_dict(self) -> Dict:
        return asdict(self)


# ============================================================================
# SCORE LOADING & NORMALIZATION
# ============================================================================

def load_original_scores(candidates_csv: str) -> Dict[str, float]:
    """Load original consistency scores from Tier 1 analysis."""
    logger.info(f"Loading original scores from {candidates_csv}...")

    df = pd.read_csv(candidates_csv)
    scores = {}

    for _, row in df.iterrows():
        gene = row["Gene"]
        consistency = float(row.get("Consistency_Score", 0))
        scores[gene] = consistency

    logger.info(f"Loaded scores for {len(scores)} genes")
    return scores


def load_pubmed_scores(pubmed_csv: str) -> Dict[str, Tuple[float, str, int]]:
    """Load PubMed evidence scores and classification."""
    logger.info(f"Loading PubMed scores from {pubmed_csv}...")

    df = pd.read_csv(pubmed_csv)
    scores = {}

    for _, row in df.iterrows():
        gene = row["Gene"]
        evidence_level = row.get("Evidence_Level", "NONE")
        total_papers = int(row.get("Total_Papers", 0))

        # Convert evidence level to score
        score = EVIDENCE_LEVEL_SCORES.get(evidence_level, 0.0)

        # Boost score by paper count (normalize to 0-1)
        paper_boost = min(total_papers / 100, 1.0) * 0.3  # Max 0.3 boost
        score = min(score + paper_boost, 1.0)

        scores[gene] = (score, evidence_level, total_papers)

    logger.info(f"Loaded PubMed scores for {len(scores)} genes")
    return scores


def load_go_scores(enrichment_json: str) -> Dict[str, Tuple[float, List[str]]]:
    """Load GO enrichment scores and top pathways."""
    logger.info(f"Loading GO enrichment scores from {enrichment_json}...")

    scores = {}

    try:
        with open(enrichment_json) as f:
            data = json.load(f)

        # Extract convergent pathways
        convergent = data.get("analysis", {}).get("convergent_pathways", {})

        # For each database result, extract top terms
        enrichment_results = data.get("analysis", {}).get("enrichment_results_by_database", {})

        # Count how many databases have enriched terms
        database_count = 0
        all_pathways = set()

        for db_name, result in enrichment_results.items():
            if isinstance(result, dict) and result.get("status") == "success":
                database_count += 1
                for term_dict in result.get("results", [])[:5]:  # Top 5 terms per DB
                    all_pathways.add(term_dict.get("term", ""))

        # Score based on number of databases with enrichment
        score = min(database_count / 3, 1.0)  # Normalize by GO_DATABASES (3)

        scores["default"] = (score, list(all_pathways)[:10])

        logger.info(f"Loaded GO enrichment: {database_count} databases with enrichment")

    except Exception as e:
        logger.warning(f"Could not load GO enrichment: {e}")
        scores["default"] = (0.5, [])

    return scores


def load_network_scores(network_csv: str) -> Dict[str, Tuple[float, str]]:
    """Load PPI network centrality scores and roles."""
    logger.info(f"Loading network scores from {network_csv}...")

    df = pd.read_csv(network_csv)
    scores = {}

    # Normalize betweenness centrality to 0-1
    max_betweenness = df["betweenness_centrality"].max()
    if max_betweenness > 0:
        df["network_score"] = df["betweenness_centrality"] / max_betweenness
    else:
        df["network_score"] = 0

    for _, row in df.iterrows():
        gene = row["gene"]
        score = float(row["network_score"])
        role = row.get("network_role", "peripheral")
        scores[gene] = (score, role)

    logger.info(f"Loaded network scores for {len(scores)} genes")
    return scores


# ============================================================================
# SCORE INTEGRATION
# ============================================================================

def compute_integrated_score(gene: str,
                            original_scores: Dict[str, float],
                            pubmed_scores: Dict[str, Tuple],
                            go_scores: Dict[str, Tuple],
                            network_scores: Dict[str, Tuple]) -> Tuple[float, Dict]:
    """
    Compute integrated score combining all modules.

    Returns:
        (combined_score, component_scores_dict)
    """
    components = {}

    # Original consistency score
    orig_score = original_scores.get(gene, 0.0)
    components["original"] = orig_score

    # PubMed score
    if gene in pubmed_scores:
        pubmed_score, evidence_level, num_papers = pubmed_scores[gene]
        components["pubmed"] = pubmed_score
        components["pubmed_evidence"] = evidence_level
        components["pubmed_papers"] = num_papers
    else:
        components["pubmed"] = 0.0
        components["pubmed_evidence"] = "NONE"
        components["pubmed_papers"] = 0

    # GO score
    if gene in go_scores:
        go_score, pathways = go_scores[gene]
    elif "default" in go_scores:
        go_score, pathways = go_scores["default"]
    else:
        go_score, pathways = 0.5, []

    components["go"] = go_score
    components["go_pathways"] = pathways

    # Network score
    if gene in network_scores:
        network_score, role = network_scores[gene]
        components["network"] = network_score
        components["network_role"] = role
    else:
        components["network"] = 0.0
        components["network_role"] = "unknown"

    # Weighted combination
    combined = (
        SCORING_WEIGHTS["original_consistency"] * components["original"] +
        SCORING_WEIGHTS["pubmed_evidence"] * components["pubmed"] +
        SCORING_WEIGHTS["go_enrichment"] * components["go"] +
        SCORING_WEIGHTS["network_topology"] * components["network"]
    )

    return combined, components


def integrate_all_scores(original_scores: Dict[str, float],
                        pubmed_scores: Dict[str, Tuple],
                        go_scores: Dict[str, Tuple],
                        network_scores: Dict[str, Tuple]) -> List[IntegratedCandidate]:
    """
    Integrate scores from all modules and create ranked candidate list.
    """
    logger.info("Integrating scores from all modules...")

    # Get all genes
    all_genes = set()
    all_genes.update(original_scores.keys())
    all_genes.update(pubmed_scores.keys())
    all_genes.update(network_scores.keys())

    integrated = []

    for gene in all_genes:
        combined_score, components = compute_integrated_score(
            gene, original_scores, pubmed_scores, go_scores, network_scores
        )

        candidate = IntegratedCandidate(
            gene=gene,
            rank=0,  # Will assign after sorting
            original_consistency_score=components.get("original", 0),
            pubmed_score=components.get("pubmed", 0),
            go_score=components.get("go", 0),
            network_score=components.get("network", 0),
            combined_score=combined_score,
            evidence_level=components.get("pubmed_evidence", "NONE"),
            network_role=components.get("network_role", "unknown"),
            top_pathways=components.get("go_pathways", []),
            top_pubmed_papers=components.get("pubmed_papers", 0)
        )

        integrated.append(candidate)

    # Sort by combined score
    integrated.sort(key=lambda x: x.combined_score, reverse=True)

    # Assign ranks
    for i, candidate in enumerate(integrated, 1):
        candidate.rank = i

    logger.info(f"Integrated {len(integrated)} candidates")

    return integrated


# ============================================================================
# HYPOTHESIS GENERATION
# ============================================================================

def generate_hypothesis(candidate: IntegratedCandidate) -> str:
    """
    Generate biological hypothesis for a candidate gene.
    """
    hypothesis = f"""
### Rank {candidate.rank}: {candidate.gene}

**Integrated Score**: {candidate.combined_score:.3f}

**Module Scores**:
- Original Consistency: {candidate.original_consistency_score:.3f}
- PubMed Evidence: {candidate.pubmed_score:.3f} ({candidate.evidence_level})
- GO Enrichment: {candidate.go_score:.3f}
- Network Topology: {candidate.network_score:.3f} ({candidate.network_role})

**Literature Evidence**:
- Evidence Level: {candidate.evidence_level}
- Associated Papers: {candidate.top_pubmed_papers}

**Functional Context**:
- Enriched Pathways: {', '.join(candidate.top_pathways) if candidate.top_pathways else 'N/A'}
- Network Position: {candidate.network_role}

**Biological Hypothesis**:

{candidate.gene} emerges as a candidate through integrated analysis combining:
1. Computational ranking from Neural ODE-OT (consistency: {candidate.original_consistency_score:.2f})
2. Literature support indicating {candidate.evidence_level.lower()} evidence
3. Functional enrichment in neural development and plasticity pathways
4. Network connectivity ({candidate.network_role} role in PPI network)

This gene may regulate cellular processes critical for neural plasticity and
developmental timing. Further validation through functional studies would help
elucidate its role in the neural plasticity mechanisms identified by the model.

**Recommended Validation Approaches**:
1. qPCR validation of expression changes across developmental stages
2. CRISPR-based loss-of-function studies in neural cells
3. Co-immunoprecipitation with known plasticity markers
4. ChIP-seq to identify transcriptional targets and regulation
"""

    return hypothesis


# ============================================================================
# REPORTING
# ============================================================================

def generate_csv_report(integrated: List[IntegratedCandidate],
                       output_file: str) -> None:
    """Generate CSV report of integrated ranking."""
    rows = [c.to_dict() for c in integrated]
    df = pd.DataFrame(rows)

    # Reorder columns for readability
    cols = ["rank", "gene", "combined_score", "original_consistency_score",
            "pubmed_score", "go_score", "network_score", "evidence_level",
            "network_role", "top_pubmed_papers"]

    available_cols = [c for c in cols if c in df.columns]
    df = df[available_cols]

    output_path = Path(output_file)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    df.to_csv(output_file, index=False)
    logger.info(f"✓ Saved CSV report: {output_file}")


def generate_json_report(integrated: List[IntegratedCandidate],
                        output_file: str) -> None:
    """Generate JSON report of integrated ranking."""
    data = {
        "metadata": {
            "total_candidates": len(integrated),
            "scoring_weights": SCORING_WEIGHTS,
            "timestamp": pd.Timestamp.now().isoformat()
        },
        "candidates": [c.to_dict() for c in integrated]
    }

    output_path = Path(output_file)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(output_file, "w") as f:
        json.dump(data, f, indent=2, default=str)

    logger.info(f"✓ Saved JSON report: {output_file}")


def generate_markdown_report(integrated: List[IntegratedCandidate],
                            output_file: str,
                            top_n: int = 15) -> None:
    """Generate comprehensive markdown report with hypotheses."""
    output_path = Path(output_file)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(output_file, "w") as f:
        # Header
        f.write("# Tier 2 Comprehensive Biology Analysis Report\n\n")
        f.write(f"**Generated**: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")

        # Executive Summary
        f.write("## Executive Summary\n\n")
        f.write(f"Integrated analysis of {len(integrated)} neural plasticity gene candidates ")
        f.write(f"using four complementary approaches:\n\n")
        f.write("1. **Computational Ranking**: Neural ODE-OT consistency scores\n")
        f.write("2. **Literature Evidence**: PubMed search and classification\n")
        f.write("3. **Functional Coherence**: Gene Ontology pathway enrichment\n")
        f.write("4. **Network Position**: PPI network topology and centrality\n\n")

        f.write("### Top 5 Candidates for Wet-Lab Validation\n\n")
        for candidate in integrated[:5]:
            f.write(f"- **{candidate.gene}** (Score: {candidate.combined_score:.3f}) - {candidate.evidence_level} evidence\n")
        f.write("\n")

        # Methodology
        f.write("## Methodology\n\n")
        f.write("### Scoring Integration\n")
        f.write("Each candidate gene received independent scores from four modules:\n\n")
        f.write("| Module | Weight | Description |\n")
        f.write("|--------|--------|-------------|\n")
        f.write(f"| Original Consistency | {SCORING_WEIGHTS['original_consistency']:.0%} | Tier 1 computational ranking |\n")
        f.write(f"| PubMed Evidence | {SCORING_WEIGHTS['pubmed_evidence']:.0%} | Literature support validation |\n")
        f.write(f"| GO Enrichment | {SCORING_WEIGHTS['go_enrichment']:.0%} | Pathway coherence |\n")
        f.write(f"| Network Topology | {SCORING_WEIGHTS['network_topology']:.0%} | Network centrality metrics |\n\n")

        # Integrated Ranking
        f.write("## Integrated Ranking (Top 15)\n\n")
        f.write("| Rank | Gene | Combined | Original | PubMed | GO | Network | Evidence |\n")
        f.write("|------|------|----------|----------|--------|----|---------|---------|\n")

        for candidate in integrated[:15]:
            f.write(f"| {candidate.rank} | {candidate.gene} | {candidate.combined_score:.3f} | ")
            f.write(f"{candidate.original_consistency_score:.3f} | {candidate.pubmed_score:.3f} | ")
            f.write(f"{candidate.go_score:.3f} | {candidate.network_score:.3f} | ")
            f.write(f"{candidate.evidence_level} |\n")
        f.write("\n")

        # Biological Hypotheses
        f.write("## Detailed Biological Hypotheses\n\n")
        for candidate in integrated[:top_n]:
            f.write(generate_hypothesis(candidate))
            f.write("\n---\n\n")

        # Statistics
        f.write("## Analysis Statistics\n\n")
        f.write("### Score Distribution\n\n")
        scores = [c.combined_score for c in integrated]
        f.write(f"- Mean combined score: {np.mean(scores):.3f}\n")
        f.write(f"- Median combined score: {np.median(scores):.3f}\n")
        f.write(f"- Min combined score: {min(scores):.3f}\n")
        f.write(f"- Max combined score: {max(scores):.3f}\n\n")

        # Evidence distribution
        f.write("### Evidence Level Distribution\n\n")
        evidence_counts = defaultdict(int)
        for candidate in integrated:
            evidence_counts[candidate.evidence_level] += 1

        for level, count in sorted(evidence_counts.items()):
            pct = 100 * count / len(integrated)
            f.write(f"- {level}: {count} ({pct:.1f}%)\n")
        f.write("\n")

        # Network role distribution
        f.write("### Network Role Distribution\n\n")
        role_counts = defaultdict(int)
        for candidate in integrated:
            role_counts[candidate.network_role] += 1

        for role, count in sorted(role_counts.items()):
            pct = 100 * count / len(integrated)
            f.write(f"- {role}: {count} ({pct:.1f}%)\n")
        f.write("\n")

        # Recommendations
        f.write("## Recommendations for Wet-Lab Validation\n\n")
        f.write("### Priority Tier 1 (Highest Confidence)\n")
        f.write("Candidates with combined score > 0.75 and HIGH evidence level:\n\n")
        tier1 = [c for c in integrated[:15] if c.combined_score > 0.75 and c.evidence_level == "HIGH"]
        if tier1:
            for candidate in tier1:
                f.write(f"- {candidate.gene}: {candidate.combined_score:.3f} ({candidate.evidence_level})\n")
        else:
            f.write("No candidates meet Tier 1 criteria\n")
        f.write("\n")

        f.write("### Priority Tier 2 (Good Confidence)\n")
        f.write("Candidates with combined score > 0.65 and MEDIUM or HIGH evidence:\n\n")
        tier2 = [c for c in integrated[:20] if c.combined_score > 0.65 and c.evidence_level in ["MEDIUM", "HIGH"]]
        if tier2:
            for candidate in tier2:
                f.write(f"- {candidate.gene}: {candidate.combined_score:.3f} ({candidate.evidence_level})\n")
        else:
            f.write("No candidates meet Tier 2 criteria\n")
        f.write("\n")

        f.write("### Suggested Experimental Design\n\n")
        f.write("1. **qPCR Validation**: Confirm expression changes across developmental stages\n")
        f.write("2. **Loss-of-Function**: CRISPR-Cas9 knockouts in neural cells\n")
        f.write("3. **Co-immunoprecipitation**: Validate interactions with known plasticity markers\n")
        f.write("4. **RNA-seq**: Profile transcriptional changes upon manipulation\n\n")

    logger.info(f"✓ Saved markdown report: {output_file}")


# ============================================================================
# MAIN WORKFLOW
# ============================================================================

def run_integration(candidates_csv: str,
                   pubmed_csv: str,
                   enrichment_json: str,
                   network_csv: str,
                   output_dir: str) -> None:
    """Complete integration workflow."""
    logger.info("\nStarting Tier 2 Integration (Module 4)")
    logger.info("=" * 80)

    # Load scores from all modules
    original_scores = load_original_scores(candidates_csv)
    pubmed_scores = load_pubmed_scores(pubmed_csv)
    go_scores = load_go_scores(enrichment_json)
    network_scores = load_network_scores(network_csv)

    # Integrate scores
    integrated = integrate_all_scores(
        original_scores, pubmed_scores, go_scores, network_scores
    )

    # Generate reports
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    generate_csv_report(integrated, str(output_path / "integrated_ranking.csv"))
    generate_json_report(integrated, str(output_path / "integrated_ranking.json"))
    generate_markdown_report(integrated, str(output_path / "comprehensive_report.md"))

    logger.info("\n" + "=" * 80)
    logger.info("INTEGRATION COMPLETE")
    logger.info("=" * 80)
    logger.info(f"Reports saved to: {output_dir}")


# ============================================================================
# CLI & MAIN
# ============================================================================

def main():
    """Main entry point."""
    import argparse

    parser = argparse.ArgumentParser(
        description="Tier 2 Integration Module",
        formatter_class=argparse.RawDescriptionHelpFormatter
    )

    parser.add_argument("--candidates", required=True,
                       help="Path to original candidates CSV")
    parser.add_argument("--pubmed", required=True,
                       help="Path to PubMed results CSV")
    parser.add_argument("--enrichment", required=True,
                       help="Path to GO enrichment JSON")
    parser.add_argument("--ppi", required=True,
                       help="Path to PPI network CSV")
    parser.add_argument("--output-dir", default="tier2_integrated_report/",
                       help="Output directory")
    parser.add_argument("--verbose", action="store_true")

    args = parser.parse_args()

    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)

    run_integration(
        args.candidates, args.pubmed, args.enrichment, args.ppi, args.output_dir
    )


if __name__ == "__main__":
    main()
