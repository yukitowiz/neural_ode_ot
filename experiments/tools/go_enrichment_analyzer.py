#!/usr/bin/env python3
"""
Tier 2-2: Gene Ontology Enrichment Analyzer
============================================

Identifies enriched Gene Ontology terms in novel candidates and validates
coherence with known plasticity pathways.

Features:
- Multi-database enrichment (GO terms, KEGG, Reactome)
- Evidence convergence analysis across databases
- Pathway visualization and heatmaps
- Plasticity pathway validation
- Comprehensive JSON + CSV reporting

Usage:
    python go_enrichment_analyzer.py \
        --candidates experiments/analysis/novel_candidates_ranked.csv \
        --output-dir experiments/analysis/go_enrichment/ \
        --top-n 50 \
        --make-plots \
        --verbose

Author: Neural ODE-OT Tier 2 Team
"""

import json
import logging
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple, Any
from dataclasses import dataclass, asdict
from collections import defaultdict
import csv

try:
    import gseapy
    import pandas as pd
    import numpy as np
except ImportError as e:
    print(f"ERROR: Missing required package: {e}")
    print("Install with: pip install gseapy pandas numpy")
    exit(1)

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s [%(levelname)s] %(message)s'
)
logger = logging.getLogger(__name__)

# Visualization (optional)
try:
    import matplotlib.pyplot as plt
    import seaborn as sns
    PLOTTING_AVAILABLE = True
except ImportError:
    PLOTTING_AVAILABLE = False
    logger.warning("Matplotlib/Seaborn not available - plots disabled")


# ============================================================================
# CONFIGURATION
# ============================================================================

# Gene Ontology databases to query
GO_DATABASES = [
    "GO_Biological_Process_2021",
    "GO_Cellular_Component_2021",
    "GO_Molecular_Function_2021"
]

# Additional enrichment databases
PATHWAY_DATABASES = [
    "KEGG_2019_Human",
    "Reactome_2022",
    "Human_Phenotype_Ontology"
]

# All databases to analyze
ALL_DATABASES = GO_DATABASES + PATHWAY_DATABASES

# Known plasticity-related pathways
PLASTICITY_PATHWAYS = {
    "synaptic_plasticity": [
        "synaptic plasticity", "long-term potentiation", "long-term depression",
        "STDP", "synaptic transmission", "neurotransmitter"
    ],
    "mitochondrial": [
        "mitochondrial", "oxidative", "energy metabolism", "ATP", "NAD+",
        "stress response", "ROS"
    ],
    "transcription": [
        "transcription", "gene expression", "chromatin", "histone", "epigenetic",
        "transcription factor", "RNA binding"
    ],
    "protein_synthesis": [
        "translation", "ribosome", "protein synthesis", "mTOR", "protein folding"
    ],
    "learning_memory": [
        "learning", "memory", "cognitive", "behavior", "neuronal plasticity",
        "dendritic", "spine"
    ]
}

# Enrichment significance threshold
P_VALUE_THRESHOLD = 0.05
MIN_OVERLAP = 2  # Minimum genes in term for significance


@dataclass
class EnrichmentResult:
    """Data class for enrichment analysis result."""
    database: str
    term: str
    genes: List[str]
    p_value: float
    adjusted_p_value: float
    overlap: str
    gene_count: int

    def to_dict(self) -> Dict:
        return asdict(self)


@dataclass
class GeneSetAnalysis:
    """Data class for complete gene set analysis."""
    gene_set_name: str
    input_genes: List[str]
    enrichment_results: Dict[str, List[Dict]]  # database -> [results]
    convergent_pathways: Dict[str, int]  # pathway name -> occurrence count
    status: str
    message: str = ""


# ============================================================================
# GENE SET PREPARATION
# ============================================================================

def read_candidates_csv(csv_file: str, top_n: int = 50) -> List[str]:
    """
    Read candidate genes from ranked CSV file.

    Args:
        csv_file: Path to novel_candidates_ranked.csv
        top_n: Number of top candidates to return

    Returns:
        List of gene symbols
    """
    df = pd.read_csv(csv_file)
    genes = df["Gene"].head(top_n).tolist()
    logger.info(f"Loaded {len(genes)} genes from {csv_file}")
    return genes


def read_known_markers_json(json_file: str) -> Dict[str, List[str]]:
    """
    Read known markers from JSON file.

    Args:
        json_file: Path to known_markers.json

    Returns:
        Dictionary with marker categories
    """
    try:
        with open(json_file) as f:
            data = json.load(f)
        logger.info(f"Loaded known markers from {json_file}")
        return data
    except Exception as e:
        logger.warning(f"Could not load known markers: {e}")
        return {}


def filter_pseudogenes(gene_list: List[str]) -> List[str]:
    """
    Remove pseudogenes and non-coding RNA genes.

    Simple heuristic-based filtering using naming conventions.
    """
    filtered = []
    pseudogene_prefixes = ["RP11-", "RP13-", "AC", "AL", "FP", "KB"]
    pseudogene_suffixes = ["-AS1", "-OT1", "-IT1", "-DT"]

    for gene in gene_list:
        # Skip if matches pseudogene patterns
        if any(gene.startswith(p) for p in pseudogene_prefixes):
            logger.debug(f"Filtered pseudogene: {gene}")
            continue
        if any(gene.endswith(s) for s in pseudogene_suffixes):
            logger.debug(f"Filtered non-coding RNA: {gene}")
            continue
        filtered.append(gene)

    logger.info(f"Filtered: {len(gene_list)} → {len(filtered)} genes")
    return filtered


def prepare_gene_sets(candidates_csv: str,
                     known_markers_json: Optional[str] = None,
                     rank_cutoff: int = 50,
                     high_confidence_cutoff: float = 0.7) -> Dict[str, List[str]]:
    """
    Prepare multiple gene sets for enrichment analysis.

    Returns:
        Dictionary with various gene sets
    """
    # Load candidate genes
    all_candidates = read_candidates_csv(candidates_csv)

    gene_sets = {
        "top_candidates": all_candidates[:rank_cutoff]
    }

    # High-confidence candidates (based on consistency score)
    df = pd.read_csv(candidates_csv)
    high_confidence = df[
        df["Consistency_Score"] >= high_confidence_cutoff
    ]["Gene"].tolist()
    gene_sets["high_confidence"] = high_confidence[:rank_cutoff]

    # Known markers if available
    if known_markers_json and Path(known_markers_json).exists():
        markers_data = read_known_markers_json(known_markers_json)
        if isinstance(markers_data, dict):
            all_markers = []
            for category_genes in markers_data.values():
                if isinstance(category_genes, list):
                    all_markers.extend(category_genes)
            gene_sets["known_markers"] = all_markers

    # Filter pseudogenes
    for key in gene_sets:
        gene_sets[key] = filter_pseudogenes(gene_sets[key])
        logger.info(f"Gene set '{key}': {len(gene_sets[key])} genes")

    return gene_sets


# ============================================================================
# ENRICHMENT ANALYSIS
# ============================================================================

def run_enrichr(gene_list: List[str],
               database: str,
               gene_set_name: str = "genes") -> Dict[str, Any]:
    """
    Run enrichment analysis using gseapy Enrichr.

    Args:
        gene_list: List of gene symbols
        database: Database name (GO_Biological_Process_2021, KEGG_2019_Human, etc.)
        gene_set_name: Name for this gene set

    Returns:
        Dictionary with enrichment results
    """
    if not gene_list:
        logger.warning(f"Empty gene list for {database}")
        return {"status": "error", "message": "Empty gene list"}

    logger.info(f"Running enrichment: {gene_set_name} vs {database}")

    try:
        # Run enrichment using gseapy
        results = gseapy.enrichr(
            gene_list=gene_list,
            gene_sets=database,
            outdir=None,  # Don't write intermediate files
            cutoff=P_VALUE_THRESHOLD
        )

        if hasattr(results, 'results'):
            enrichment_df = results.results
        else:
            enrichment_df = results

        # Convert to list of dicts for JSON serialization
        results_list = []
        for _, row in enrichment_df.iterrows():
            result_dict = {
                "term": row.get("Term", "Unknown"),
                "overlap": row.get("Overlap", "0/0"),
                "p_value": float(row.get("P-value", 1.0)),
                "adjusted_p_value": float(row.get("Adjusted P-value", 1.0)),
                "combined_score": float(row.get("Combined Score", 0.0)),
                "genes": row.get("Genes", "").split(";") if "Genes" in row else []
            }
            results_list.append(result_dict)

        logger.info(f"✓ Found {len(results_list)} enriched terms")

        return {
            "database": database,
            "gene_set": gene_set_name,
            "input_genes": len(gene_list),
            "enriched_terms": len(results_list),
            "results": results_list,
            "status": "success"
        }

    except Exception as e:
        logger.error(f"Error in enrichment: {e}")
        return {
            "database": database,
            "gene_set": gene_set_name,
            "status": "error",
            "message": str(e)
        }


def run_multi_enrichment(gene_set: List[str],
                        gene_set_name: str = "genes",
                        databases: Optional[List[str]] = None) -> Dict[str, Dict]:
    """
    Run enrichment across multiple databases.

    Args:
        gene_set: List of gene symbols
        gene_set_name: Name of gene set
        databases: List of databases to use (default: GO_DATABASES)

    Returns:
        Dictionary mapping database -> enrichment results
    """
    if databases is None:
        databases = GO_DATABASES

    results = {}

    for db in databases:
        result = run_enrichr(gene_set, db, gene_set_name)
        results[db] = result

    return results


# ============================================================================
# CONVERGENCE ANALYSIS
# ============================================================================

def analyze_convergence(enrichment_results: Dict[str, Dict]) -> Dict[str, int]:
    """
    Identify pathways that appear across multiple databases.

    Args:
        enrichment_results: Results from run_multi_enrichment

    Returns:
        Dictionary mapping pathway -> count (number of databases)
    """
    pathway_counts = defaultdict(int)
    pathway_genes = defaultdict(set)

    for database, result in enrichment_results.items():
        if result.get("status") == "success":
            for term_dict in result.get("results", []):
                term_name = term_dict.get("term", "Unknown")

                # Normalize term name (lowercase, strip)
                term_normalized = term_name.lower().strip()

                pathway_counts[term_normalized] += 1
                genes = term_dict.get("genes", [])
                pathway_genes[term_normalized].update(genes)

    # Sort by convergence (count) and return
    convergent = sorted(
        [(p, c) for p, c in pathway_counts.items()],
        key=lambda x: x[1],
        reverse=True
    )

    logger.info(f"Found {len(convergent)} unique pathways")
    logger.info("Top convergent pathways:")
    for pathway, count in convergent[:10]:
        logger.info(f"  {pathway}: {count} databases")

    return dict(convergent)


def identify_plasticity_pathways(enrichment_results: Dict[str, Dict]) -> Dict[str, List[str]]:
    """
    Identify which enriched terms relate to known plasticity pathways.

    Args:
        enrichment_results: Results from run_multi_enrichment

    Returns:
        Dictionary mapping plasticity category -> [relevant terms]
    """
    plasticity_matches = defaultdict(list)

    all_terms = set()
    for result in enrichment_results.values():
        if result.get("status") == "success":
            for term_dict in result.get("results", []):
                all_terms.add(term_dict.get("term", "").lower())

    for category, keywords in PLASTICITY_PATHWAYS.items():
        for term in all_terms:
            if any(kw.lower() in term for kw in keywords):
                plasticity_matches[category].append(term)

    logger.info(f"\nPlasticity pathway matches:")
    for category, terms in plasticity_matches.items():
        logger.info(f"  {category}: {len(terms)} terms")

    return dict(plasticity_matches)


# ============================================================================
# VISUALIZATION
# ============================================================================

def plot_enrichment_barplot(enrichment_results: Dict[str, Dict],
                           output_file: str,
                           top_n: int = 15) -> None:
    """
    Create barplot of top enriched terms by p-value.

    Args:
        enrichment_results: Results from run_multi_enrichment
        output_file: Path to save figure
        top_n: Number of top terms to show
    """
    if not PLOTTING_AVAILABLE:
        logger.warning("Plotting not available (matplotlib/seaborn not installed)")
        return

    # Collect all terms with p-values
    terms_data = []
    for db, result in enrichment_results.items():
        if result.get("status") == "success":
            for term_dict in result.get("results", [])[:top_n]:
                terms_data.append({
                    "term": term_dict.get("term", ""),
                    "p_value": term_dict.get("adjusted_p_value", 1.0),
                    "database": db
                })

    if not terms_data:
        logger.warning("No enrichment data to plot")
        return

    df_plot = pd.DataFrame(terms_data)
    df_top = df_plot.nsmallest(top_n, "p_value")

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.barh(df_top["term"], -np.log10(df_top["p_value"]))
    ax.set_xlabel("-log10(Adjusted p-value)")
    ax.set_title("Top Enriched GO Terms")
    ax.invert_yaxis()

    plt.tight_layout()
    plt.savefig(output_file, dpi=300, bbox_inches="tight")
    plt.close()

    logger.info(f"✓ Saved barplot: {output_file}")


def plot_convergence_heatmap(enrichment_results: Dict[str, Dict],
                            output_file: str,
                            top_n: int = 20) -> None:
    """
    Create heatmap showing term-database convergence.

    Args:
        enrichment_results: Results from run_multi_enrichment
        output_file: Path to save figure
        top_n: Number of top pathways to show
    """
    if not PLOTTING_AVAILABLE:
        logger.warning("Plotting not available")
        return

    # Build term x database matrix
    terms_set = set()
    data_matrix = defaultdict(lambda: defaultdict(float))

    for db, result in enrichment_results.items():
        if result.get("status") == "success":
            for term_dict in result.get("results", []):
                term = term_dict.get("term", "Unknown")[:50]  # Truncate long names
                p_val = term_dict.get("adjusted_p_value", 1.0)
                data_matrix[term][db] = -np.log10(p_val) if p_val > 0 else 0
                terms_set.add(term)

    if not terms_set:
        logger.warning("No data for heatmap")
        return

    # Select top terms
    term_scores = {t: max(data_matrix[t].values()) for t in terms_set}
    top_terms = sorted(term_scores.items(), key=lambda x: x[1], reverse=True)[:top_n]
    top_terms = [t[0] for t in top_terms]

    # Create matrix
    matrix_data = []
    for term in top_terms:
        row = [data_matrix[term].get(db, 0) for db in sorted(enrichment_results.keys())]
        matrix_data.append(row)

    matrix = np.array(matrix_data)

    # Plot
    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(matrix, xticklabels=sorted(enrichment_results.keys()),
                yticklabels=top_terms, cmap="viridis", ax=ax)
    ax.set_title("GO Term Enrichment Across Databases")
    ax.set_xlabel("Database")
    ax.set_ylabel("GO Term")

    plt.tight_layout()
    plt.savefig(output_file, dpi=300, bbox_inches="tight")
    plt.close()

    logger.info(f"✓ Saved heatmap: {output_file}")


# ============================================================================
# REPORTING
# ============================================================================

def generate_enrichment_csv(enrichment_results: Dict[str, Dict],
                          output_file: str) -> None:
    """
    Generate CSV report of enriched terms.

    Args:
        enrichment_results: Results from run_multi_enrichment
        output_file: Path to save CSV
    """
    rows = []

    for database, result in enrichment_results.items():
        if result.get("status") == "success":
            for term_dict in result.get("results", []):
                rows.append({
                    "Database": database,
                    "Term": term_dict.get("term", ""),
                    "P_Value": term_dict.get("p_value", 1.0),
                    "Adjusted_P_Value": term_dict.get("adjusted_p_value", 1.0),
                    "Combined_Score": term_dict.get("combined_score", 0.0),
                    "Overlap": term_dict.get("overlap", "0/0"),
                    "Genes": ";".join(term_dict.get("genes", []))
                })

    output_path = Path(output_file)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    df = pd.DataFrame(rows)
    df.to_csv(output_file, index=False)

    logger.info(f"✓ Saved CSV: {output_file}")


def generate_json_report(analysis: GeneSetAnalysis,
                        convergent_pathways: Dict[str, int],
                        plasticity_pathways: Dict[str, List[str]],
                        output_file: str) -> None:
    """
    Generate comprehensive JSON report.

    Args:
        analysis: GeneSetAnalysis object
        convergent_pathways: Convergence analysis
        plasticity_pathways: Plasticity pathway matching
        output_file: Path to save JSON
    """
    report = {
        "metadata": {
            "gene_set": analysis.gene_set_name,
            "input_genes": len(analysis.input_genes),
            "status": analysis.status
        },
        "analysis": {
            "enrichment_results_by_database": analysis.enrichment_results,
            "convergent_pathways": convergent_pathways,
            "plasticity_pathway_matches": plasticity_pathways
        }
    }

    output_path = Path(output_file)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(output_file, "w") as f:
        json.dump(report, f, indent=2, default=str)

    logger.info(f"✓ Saved JSON: {output_file}")


def generate_text_summary(analysis: GeneSetAnalysis,
                         convergent_pathways: Dict[str, int],
                         output_file: str) -> None:
    """
    Generate human-readable text summary.

    Args:
        analysis: GeneSetAnalysis object
        convergent_pathways: Convergence analysis
        output_file: Path to save text
    """
    output_path = Path(output_file)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(output_file, "w") as f:
        f.write("=" * 80 + "\n")
        f.write(f"GO ENRICHMENT ANALYSIS: {analysis.gene_set_name}\n")
        f.write("=" * 80 + "\n\n")

        f.write("INPUT\n")
        f.write("-" * 80 + "\n")
        f.write(f"Number of genes: {len(analysis.input_genes)}\n")
        f.write(f"Status: {analysis.status}\n\n")

        f.write("ENRICHMENT RESULTS BY DATABASE\n")
        f.write("-" * 80 + "\n")
        for db, results in analysis.enrichment_results.items():
            if isinstance(results, dict) and results.get("status") == "success":
                count = results.get("enriched_terms", 0)
                f.write(f"  {db}: {count} enriched terms\n")
        f.write("\n")

        f.write("TOP CONVERGENT PATHWAYS\n")
        f.write("-" * 80 + "\n")
        for pathway, count in list(convergent_pathways.items())[:20]:
            f.write(f"  {pathway}: {count} databases\n")

        f.write("\n" + "=" * 80 + "\n")

    logger.info(f"✓ Saved text summary: {output_file}")


# ============================================================================
# MAIN WORKFLOW
# ============================================================================

def analyze_gene_set(candidates_csv: str,
                    gene_set_name: str = "top_candidates",
                    rank_cutoff: int = 50,
                    output_dir: str = "go_enrichment",
                    make_plots: bool = False) -> GeneSetAnalysis:
    """
    Complete workflow: prepare genes, run enrichment, analyze, report.

    Args:
        candidates_csv: Path to novel_candidates_ranked.csv
        gene_set_name: Name of this gene set
        rank_cutoff: Number of top candidates to analyze
        output_dir: Output directory for results
        make_plots: Whether to generate visualizations

    Returns:
        GeneSetAnalysis object with complete results
    """
    logger.info(f"\nAnalyzing gene set: {gene_set_name}")
    logger.info("=" * 80)

    # Prepare genes
    genes = read_candidates_csv(candidates_csv, top_n=rank_cutoff)
    genes = filter_pseudogenes(genes)

    # Run enrichment
    enrichment_results = run_multi_enrichment(genes, gene_set_name, GO_DATABASES)

    # Analyze convergence
    convergent_pathways = analyze_convergence(enrichment_results)

    # Identify plasticity pathways
    plasticity_matches = identify_plasticity_pathways(enrichment_results)

    # Create analysis object
    analysis = GeneSetAnalysis(
        gene_set_name=gene_set_name,
        input_genes=genes,
        enrichment_results=enrichment_results,
        convergent_pathways=convergent_pathways,
        status="success"
    )

    # Generate reports
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    # CSV reports per database
    for db in GO_DATABASES:
        if db in enrichment_results:
            csv_file = output_path / f"enrichment_{db}.csv"
            # Create simple CSV from results
            results = enrichment_results[db]
            if results.get("status") == "success":
                rows = []
                for term_dict in results.get("results", []):
                    rows.append({
                        "Term": term_dict.get("term", ""),
                        "P_Value": term_dict.get("p_value", 1.0),
                        "Adjusted_P_Value": term_dict.get("adjusted_p_value", 1.0),
                        "Genes": ";".join(term_dict.get("genes", []))
                    })
                if rows:
                    df = pd.DataFrame(rows)
                    df.to_csv(csv_file, index=False)

    # JSON reports
    generate_json_report(analysis, convergent_pathways, plasticity_matches,
                        str(output_path / "enrichment_analysis.json"))

    # Text summary
    generate_text_summary(analysis, convergent_pathways,
                         str(output_path / "enrichment_summary.txt"))

    # Plots
    if make_plots and PLOTTING_AVAILABLE:
        plot_enrichment_barplot(enrichment_results,
                               str(output_path / "enrichment_barplot.png"))
        plot_convergence_heatmap(enrichment_results,
                                str(output_path / "convergence_heatmap.png"))

    logger.info(f"✓ Analysis complete: {output_dir}")

    return analysis


# ============================================================================
# CLI & MAIN
# ============================================================================

def main():
    """Main entry point with CLI argument parsing."""
    import argparse

    parser = argparse.ArgumentParser(
        description="Gene Ontology Enrichment Analysis for Neural ODE-OT",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Analyze top 50 candidates
  python go_enrichment_analyzer.py \\
    --candidates experiments/analysis/novel_candidates_ranked.csv \\
    --output-dir experiments/analysis/go_enrichment/ \\
    --top-n 50 \\
    --make-plots

  # Analyze known markers
  python go_enrichment_analyzer.py \\
    --candidates experiments/analysis/novel_candidates_ranked.csv \\
    --known-markers experiments/known_markers.json \\
    --output-dir results/go_enrichment/
        """
    )

    parser.add_argument("--candidates", required=True,
                       help="Path to novel_candidates_ranked.csv")
    parser.add_argument("--known-markers",
                       help="Path to known_markers.json (optional)")
    parser.add_argument("--output-dir", default="go_enrichment/",
                       help="Output directory")
    parser.add_argument("--top-n", type=int, default=50,
                       help="Number of top candidates to analyze")
    parser.add_argument("--make-plots", action="store_true",
                       help="Generate visualization plots")
    parser.add_argument("--verbose", action="store_true",
                       help="Enable verbose logging")

    args = parser.parse_args()

    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)

    logger.info("Starting GO Enrichment Analysis (Tier 2-2)")

    # Analyze top candidates
    analyze_gene_set(
        candidates_csv=args.candidates,
        gene_set_name="top_candidates",
        rank_cutoff=args.top_n,
        output_dir=args.output_dir,
        make_plots=args.make_plots
    )

    logger.info("\n" + "=" * 80)
    logger.info("GO ENRICHMENT ANALYSIS COMPLETE")
    logger.info("=" * 80)
    logger.info(f"Results saved to: {args.output_dir}")


if __name__ == "__main__":
    main()
