#!/usr/bin/env python3
"""
Tier 2-1: PubMed Literature Validator Module
=============================================

Systematically searches PubMed for evidence linking genes to neuroplasticity,
neurodevelopment, and lifespan. Validates known markers and assesses novel
candidates with literature support.

Features:
- Batch search with caching (minimize API calls)
- Evidence level classification (HIGH/MEDIUM/LOW/NONE)
- Relevance scoring based on title/abstract keywords
- Rate limiting (NCBI compliant: 3 req/sec without API key)
- Comprehensive JSON + CSV reporting

Usage:
    python pubmed_literature_validator.py \
        --candidates experiments/analysis/novel_candidates_ranked.csv \
        --known-markers experiments/known_markers.json \
        --output-dir experiments/analysis/pubmed_results/ \
        --top-n 100 \
        --verbose

Example:
    python pubmed_literature_validator.py \
        --genes SIRT3 MPV17 ZNF391 BDNF EGR1 ARC \
        --search-type known_markers \
        --output-dir results/

Author: Neural ODE-OT Tier 2 Team
"""

import json
import os
import time
import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any
try:
    # Prefer built-in dataclasses (Python 3.7+)
    from dataclasses import dataclass, asdict  # type: ignore
except Exception:  # NO-SILENT-FALLBACK-EXEMPT: deferred stdlib/backport dataclasses import fallback
    # Fallbacks for older Python or missing backport:
    # 1) Try the dataclasses backport package if installed
    try:
        import dataclasses as _dataclasses_backport  # type: ignore
        dataclass = _dataclasses_backport.dataclass
        asdict = _dataclasses_backport.asdict
    except Exception:  # NO-SILENT-FALLBACK-EXEMPT: deferred minimal dataclass fallback when backport unavailable
        # 2) Minimal graceful fallback: no-op dataclass decorator and simple asdict
        # This keeps the script runnable in constrained environments but provides
        # only basic functionality (attributes will be converted via __dict__).
        def dataclass(cls=None, **kwargs):
            if cls is None:
                return lambda cls: cls
            return cls
        def asdict(obj):
            if hasattr(obj, "__dict__"):
                return dict(obj.__dict__)
            # Last resort: return empty dict
            return {}
from collections import defaultdict
import csv

# Try to import BioPython Entrez/Medline. If it's not available, provide a
# lightweight fallback implementation that uses HTTP requests to NCBI E-utilities
# and basic XML / MEDLINE text parsing so the script remains functional.
try:
    from Bio import Entrez
    from Bio import Medline
    BIOPYTHON_AVAILABLE = True
except Exception:
    BIOPYTHON_AVAILABLE = False
    # Logger is not yet configured here; use print to avoid NameError.
    print("Warning: BioPython not available; using HTTP fallbacks for Entrez/Medline")

    import xml.etree.ElementTree as ET

    class _Handle:
        """
        Minimal handle-like wrapper to mimic file-like object returned by
        Bio.Entrez functions. .read() returns a text string and .close() is a no-op.
        """
        def __init__(self, text: str):
            self._text = text

        def read(self) -> str:
            return self._text

        def close(self) -> None:
            return None

    # Lightweight Entrez shim using NCBI E-utilities (esearch, efetch)
    class Entrez:
        @staticmethod
        def esearch(db: str, term: str, retmax: int = 0, retmode: Optional[str] = None):
            params = {
                "db": db,
                "term": term,
                "retmax": str(retmax),
                "retmode": "xml"
            }
            if NCBI_API_KEY:
                params["api_key"] = NCBI_API_KEY
            # NCBI ESearch endpoint
            url = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi"
            r = requests.get(url, params=params, timeout=30)
            r.raise_for_status()
            return _Handle(r.text)

        @staticmethod
        def efetch(db: str, id: str, rettype: str = "medline", retmode: str = "text"):
            params = {
                "db": db,
                "id": id,
                "rettype": rettype,
                "retmode": retmode
            }
            if NCBI_API_KEY:
                params["api_key"] = NCBI_API_KEY
            url = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi"
            r = requests.get(url, params=params, timeout=60)
            r.raise_for_status()
            return _Handle(r.text)

        @staticmethod
        def read(handle):
            """
            Parse the XML string returned from esearch into a simple dictionary
            compatible with the previous Entrez.read usage:
                { 'Count': <count>, 'IdList': [id1, id2, ...] }
            """
            txt = handle.read()
            root = ET.fromstring(txt)
            # Extract count
            count_elem = root.find(".//Count")
            count = count_elem.text if count_elem is not None else "0"
            # Extract IdList
            ids = [el.text for el in root.findall(".//IdList/Id")]
            return {"Count": count, "IdList": ids}

    # Lightweight Medline parser fallback
    class Medline:
        @staticmethod
        def parse(handle):
            """
            Very simple MEDLINE parser that yields dict-like records.
            It handles common MEDLINE tags used in our code: PMID, TI, AB, AU, DP, SO.
            This is intentionally permissive and meant as a best-effort fallback.
            """
            text = handle.read()
            # Split records by blank line (MEDLINE separates records by empty line)
            blocks = [b for b in text.strip().split("\n\n") if b.strip()]
            def parse_block(block):
                rec = {}
                for line in block.splitlines():
                    # Tags in MEDLINE are like: 'PMID- 12345' or 'TI  - Title ...'
                    if line.startswith("PMID-"):
                        rec["PMID"] = line.split("-", 1)[1].strip()
                    elif line.startswith("TI  -"):
                        rec.setdefault("TI", "")
                        rec["TI"] += line.split("-", 1)[1].strip() + " "
                    elif line.startswith("AB  -"):
                        rec.setdefault("AB", "")
                        rec["AB"] += line.split("-", 1)[1].strip() + " "
                    elif line.startswith("AU  -"):
                        rec.setdefault("AU", [])
                        rec["AU"].append(line.split("-", 1)[1].strip())
                    elif line.startswith("DP  -"):
                        rec["DP"] = line.split("-", 1)[1].strip()
                    elif line.startswith("SO  -"):
                        rec["SO"] = line.split("-", 1)[1].strip()
                    # fallback: some tools return 'TI -' or 'TI -' variants; handle simple splits
                    elif " - " in line and len(line.split(" - ", 1)[0].strip()) <= 4:
                        tag, val = line.split(" - ", 1)
                        t = tag.strip()
                        if t == "TI":
                            rec.setdefault("TI", "")
                            rec["TI"] += val.strip() + " "
                        elif t == "AB":
                            rec.setdefault("AB", "")
                            rec["AB"] += val.strip() + " "
                        elif t == "AU":
                            rec.setdefault("AU", [])
                            rec["AU"].append(val.strip())
                return rec
            for block in blocks:
                parsed = parse_block(block)
                yield parsed


import requests
import pandas as pd


# ============================================================================
# CONFIGURATION & SETUP
# ============================================================================

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s [%(levelname)s] %(message)s'
)
logger = logging.getLogger(__name__)

# NCBI Entrez Configuration
NCBI_EMAIL = os.getenv("NCBI_EMAIL", "researcher@institution.edu")
NCBI_API_KEY = os.getenv("NCBI_API_KEY", "")

Entrez.email = NCBI_EMAIL
Entrez.tool = "NeuralODE_OT_Tier2"
if NCBI_API_KEY:
    Entrez.api_key = NCBI_API_KEY

# Rate limiting: 3 requests/second without API key, 10/sec with key
RATE_LIMIT_SEC = 0.33 if NCBI_API_KEY else 0.35

# Search strategies for different gene types
SEARCH_STRATEGIES = {
    "known_markers": {
        "query_template": "{gene} AND (neuroplasticity OR \"synaptic plasticity\" OR neurodevelopment OR \"neural development\" OR \"lifespan development\" OR \"brain development\")",
        "expected_min_papers": 20,
        "importance": "high"
    },
    "novel_candidates": {
        "query_template": "{gene} AND (brain OR neural OR neuron OR synapse OR development OR transcription)",
        "expected_min_papers": 1,
        "importance": "medium"
    }
}

# Keywords for relevance scoring
PLASTICITY_KEYWORDS = [
    "plasticity", "synaptic", "potentiation", "depression", "STDP",
    "learning", "memory", "neuronal", "neural", "development",
    "aging", "stress", "activity-dependent", "transcription",
    "mitochondrial", "metabolism", "circadian"
]

# Known markers to validate enrichment
KNOWN_PLASTICITY_MARKERS = [
    "BDNF", "NTRK2", "ARC", "EGR1", "FOS", "JUN", "NPAS4",
    "CAMK2A", "CAMK2B", "SYN1", "SYN2", "SYP", "DLG4", "HOMER1",
    "SHANK3", "GRIN1", "GRIA1", "GRIA2", "GRIA3", "CREB1",
    "ATF3", "GAP43", "NEUROCAN", "NPY", "VGF"
]


@dataclass
class PubMedSearchResult:
    """Data class for a single gene's search results."""
    gene: str
    search_type: str
    query: str
    total_count: int = 0
    papers_fetched: int = 0
    papers: List[Dict] = None
    relevance_score: float = 0.0
    evidence_level: str = "NONE"
    status: str = "success"
    message: str = ""

    def __post_init__(self):
        if self.papers is None:
            self.papers = []


# ============================================================================
# PUBMED SEARCH FUNCTIONS
# ============================================================================

def search_pubmed(gene_name: str,
                  search_type: str = "novel_candidates",
                  max_results: int = 100,
                  retries: int = 5) -> PubMedSearchResult:
    """
    Search PubMed for papers related to a gene.

    Args:
        gene_name: Official gene symbol (e.g., "SIRT3")
        search_type: "known_markers" or "novel_candidates"
        max_results: Maximum papers to fetch
        retries: Number of retry attempts on API failure

    Returns:
        PubMedSearchResult object with search metadata and papers
    """
    params = SEARCH_STRATEGIES[search_type]
    query = params["query_template"].format(gene=gene_name)

    logger.debug(f"Searching PubMed for: {gene_name}")

    for attempt in range(retries):
        try:
            # Perform search (use Entrez.read for robust parsing)
            handle = Entrez.esearch(
                db="pubmed",
                term=query,
                retmax=max_results,
                retmode="xml"
            )
            search_result = Entrez.read(handle)
            handle.close()

            total_count = int(search_result.get("Count", 0))
            pubmed_ids = search_result.get("IdList", [])[:max_results]

            logger.debug(f"  Found {total_count} papers for {gene_name}, fetching {len(pubmed_ids)}...")

            # Fetch paper details
            papers = []
            if pubmed_ids:
                papers = fetch_pubmed_details(pubmed_ids)

            # Calculate relevance
            relevance_score = calculate_relevance(papers, search_type)
            evidence_level = classify_evidence_level(total_count, relevance_score, search_type)

            result = PubMedSearchResult(
                gene=gene_name,
                search_type=search_type,
                query=query,
                total_count=total_count,
                papers_fetched=len(papers),
                papers=papers,
                relevance_score=relevance_score,
                evidence_level=evidence_level,
                status="success"
            )

            logger.info(f"✓ {gene_name}: {total_count} papers, evidence={evidence_level}")

            # Rate limiting
            time.sleep(RATE_LIMIT_SEC)

            return result

        except Exception as e:
            if attempt < retries - 1:
                # use a more conservative backoff (3^attempt seconds)
                wait_time = 3 ** attempt
                logger.warning(f"  Attempt {attempt+1} failed, retrying in {wait_time}s: {e}")
                time.sleep(wait_time)
            else:
                logger.error(f"✗ All {retries} attempts failed for {gene_name}: {e}")
                return PubMedSearchResult(
                    gene=gene_name,
                    search_type=search_type,
                    query=query,
                    status="error",
                    message=str(e)
                )

    return None


def fetch_pubmed_details(pubmed_ids: List[str], retries: int = 5) -> List[Dict]:
    """
    Fetch full details (title, abstract, authors, year) for PubMed IDs.

    Args:
        pubmed_ids: List of PubMed ID strings
        retries: Number of retry attempts

    Returns:
        List of paper metadata dictionaries
    """
    if not pubmed_ids:
        return []

    for attempt in range(retries):
        try:
            id_str = ",".join(pubmed_ids[:100])  # Limit to 100 per request

            handle = Entrez.efetch(
                db="pubmed",
                id=id_str,
                rettype="medline",
                retmode="text"
            )
            # Use Bio.Medline parser for robustness
            from Bio import Medline
            records = Medline.parse(handle)

            papers = []
            for rec in records:
                pmid = rec.get("PMID", "")
                title = rec.get("TI", "")
                abstract = rec.get("AB", "")
                authors = rec.get("AU", [])[:3] if rec.get("AU") else []
                year = rec.get("DP", "")[:4] if rec.get("DP") else "N/A"
                journal = rec.get("SO", "")
                paper = {
                    "pmid": pmid,
                    "title": title,
                    "year": year,
                    "journal": journal,
                    "authors": authors,
                    "abstract": abstract
                }
                papers.append(paper)

            handle.close()
            time.sleep(RATE_LIMIT_SEC)
            return papers

        except Exception as e:
            if attempt < retries - 1:
                # use a more conservative backoff (3^attempt seconds)
                wait_time = 3 ** attempt
                logger.warning(f"  Fetch retry {attempt+1}: {e}")
                time.sleep(wait_time)
            else:
                logger.error(f"  Failed to fetch details: {e}")
                return []

    return []


def calculate_relevance(papers: List[Dict], search_type: str) -> float:
    """
    Calculate relevance score (0-1) for papers to neuroplasticity.

    Scoring criteria:
    - Title contains neural/plasticity keywords: +0.3
    - Abstract contains relevant keywords: +0.3
    - Recent publication (2018+): +0.2
    - Journal is neuroscience-focused: +0.2
    """
    if not papers:
        return 0.0

    scores = []

    for paper in papers:
        score = 0.0

        # Title scoring
        title_lower = paper.get("title", "").lower()
        if any(kw in title_lower for kw in PLASTICITY_KEYWORDS):
            score += 0.3

        # Abstract scoring
        abstract_lower = paper.get("abstract", "").lower()
        keyword_count = sum(1 for kw in PLASTICITY_KEYWORDS if kw.lower() in abstract_lower)
        score += min(0.3, 0.05 * keyword_count)

        # Recency scoring
        try:
            year = int(paper.get("year", "2000"))
            if year >= 2018:
                score += 0.2
            elif year >= 2010:
                score += 0.1
        except (TypeError, ValueError):  # NO-SILENT-FALLBACK-EXEMPT: benign integer year-parse guard for optional recency score bonus
            pass

        # Journal scoring (heuristic: neuroscience journals)
        journal = paper.get("journal", "").lower()
        neuro_keywords = ["neuroscience", "neurology", "brain", "neural", "development", "biology"]
        if any(kw in journal for kw in neuro_keywords):
            score += 0.2

        scores.append(min(score, 1.0))

    return sum(scores) / len(scores) if scores else 0.0


def classify_evidence_level(paper_count: int,
                           relevance_score: float,
                           search_type: str) -> str:
    """
    Classify evidence level based on paper count and relevance.

    Returns: "HIGH", "MEDIUM", "LOW", or "NONE"
    """
    if paper_count == 0:
        return "NONE"

    # Thresholds vary by search type
    if search_type == "known_markers":
        if paper_count >= 50 and relevance_score >= 0.5:
            return "HIGH"
        elif paper_count >= 20 and relevance_score >= 0.3:
            return "MEDIUM"
        elif paper_count >= 5:
            return "LOW"
        else:
            return "NONE"
    else:  # novel_candidates
        if paper_count >= 30 and relevance_score >= 0.6:
            return "HIGH"
        elif paper_count >= 10 and relevance_score >= 0.4:
            return "MEDIUM"
        elif paper_count >= 1:
            return "LOW"
        else:
            return "NONE"


# ============================================================================
# BATCH SEARCH WITH CACHING
# ============================================================================

def load_cache(cache_file: str) -> Dict[str, Any]:
    """Load existing search cache from JSON file."""
    cache_path = Path(cache_file)
    if cache_path.exists():
        try:
            with open(cache_path) as f:
                logger.info(f"Loaded cache from {cache_file}")
                return json.load(f)
        except Exception as e:
            logger.warning(f"Could not load cache: {e}")
    return {}


def save_cache(cache: Dict[str, Any], cache_file: str) -> None:
    """Save search cache to JSON file."""
    try:
        cache_path = Path(cache_file)
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        with open(cache_path, "w") as f:
            json.dump(cache, f, indent=2, default=str)
    except Exception as e:
        logger.warning(f"Could not save cache: {e}")


def batch_search_genes(gene_list: List[str],
                      search_type: str = "novel_candidates",
                      cache_file: str = "pubmed_cache.json",
                      force_refresh: bool = False) -> Dict[str, Dict]:
    """
    Search multiple genes with caching to minimize API calls.

    Args:
        gene_list: List of gene symbols
        search_type: "known_markers" or "novel_candidates"
        cache_file: Path to cache file
        force_refresh: If True, ignore cache and re-query all genes

    Returns:
        Dictionary mapping gene → search result
    """
    # Load existing cache
    cache = {} if force_refresh else load_cache(cache_file)

    results = {}
    queried_count = 0
    cached_count = 0

    logger.info(f"Starting batch search for {len(gene_list)} genes ({search_type})")

    for i, gene in enumerate(gene_list, 1):
        gene_upper = gene.upper()

        # Check cache
        if gene_upper in cache and not force_refresh:
            logger.info(f"[{i}/{len(gene_list)}] {gene} (cached)")
            result = cache[gene_upper]
            results[gene_upper] = result
            cached_count += 1
        else:
            logger.info(f"[{i}/{len(gene_list)}] Querying {gene}...")
            result = search_pubmed(gene_upper, search_type=search_type)
            results[gene_upper] = asdict(result)

            # Update cache
            cache[gene_upper] = asdict(result)
            save_cache(cache, cache_file)
            queried_count += 1

    logger.info(f"Batch complete: {queried_count} queried, {cached_count} cached")

    return results


# ============================================================================
# ANALYSIS & REPORTING
# ============================================================================

def analyze_results(results: Dict[str, Dict]) -> Dict[str, Any]:
    """
    Analyze aggregated search results.

    Returns:
        Summary statistics and insights
    """
    total_genes = len(results)
    successful = sum(1 for r in results.values() if r.get("status") == "success")

    evidence_counts = defaultdict(int)
    paper_counts = []
    relevance_scores = []

    for result in results.values():
        if result.get("status") == "success":
            evidence_level = result.get("evidence_level", "NONE")
            evidence_counts[evidence_level] += 1

            count = result.get("total_count", 0)
            if count > 0:
                paper_counts.append(count)
                relevance_scores.append(result.get("relevance_score", 0))

    analysis = {
        "total_genes": total_genes,
        "successful_queries": successful,
        "failed_queries": total_genes - successful,
        "evidence_distribution": dict(evidence_counts),
        "paper_count_stats": {
            "min": min(paper_counts) if paper_counts else 0,
            "max": max(paper_counts) if paper_counts else 0,
            "mean": sum(paper_counts) / len(paper_counts) if paper_counts else 0,
            "median": sorted(paper_counts)[len(paper_counts)//2] if paper_counts else 0
        },
        "relevance_stats": {
            "min": min(relevance_scores) if relevance_scores else 0,
            "max": max(relevance_scores) if relevance_scores else 0,
            "mean": sum(relevance_scores) / len(relevance_scores) if relevance_scores else 0
        }
    }

    return analysis


def generate_csv_report(results: Dict[str, Dict], output_file: str) -> None:
    """Generate CSV report from search results."""
    rows = []

    for gene, data in sorted(results.items()):
        row = {
            "Gene": gene,
            "Status": data.get("status", "unknown"),
            "Search_Type": data.get("search_type", "unknown"),
            "Total_Papers": data.get("total_count", 0),
            "Papers_Fetched": data.get("papers_fetched", 0),
            "Relevance_Score": f"{data.get('relevance_score', 0):.3f}",
            "Evidence_Level": data.get("evidence_level", "NONE"),
            "Message": data.get("message", "")
        }
        rows.append(row)

    output_path = Path(output_file)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    df = pd.DataFrame(rows)
    df.to_csv(output_file, index=False)
    logger.info(f"✓ Saved CSV report: {output_file}")


def generate_json_report(results: Dict[str, Dict],
                        analysis: Dict[str, Any],
                        output_file: str) -> None:
    """Generate comprehensive JSON report."""
    report = {
        "metadata": {
            "timestamp": pd.Timestamp.now().isoformat(),
            "ncbi_email": NCBI_EMAIL,
            "rate_limit_sec": RATE_LIMIT_SEC
        },
        "analysis": analysis,
        "results": results
    }

    output_path = Path(output_file)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(output_file, "w") as f:
        json.dump(report, f, indent=2, default=str)

    logger.info(f"✓ Saved JSON report: {output_file}")


def generate_text_summary(results: Dict[str, Dict],
                         analysis: Dict[str, Any],
                         output_file: str) -> None:
    """Generate human-readable text summary."""
    output_path = Path(output_file)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(output_file, "w") as f:
        f.write("=" * 80 + "\n")
        f.write("PUBMED LITERATURE VALIDATION REPORT\n")
        f.write("=" * 80 + "\n\n")

        # Summary statistics
        f.write("SUMMARY STATISTICS\n")
        f.write("-" * 80 + "\n")
        f.write(f"Total genes searched: {analysis['total_genes']}\n")
        f.write(f"Successful queries: {analysis['successful_queries']}\n")
        f.write(f"Failed queries: {analysis['failed_queries']}\n\n")

        # Evidence distribution
        f.write("EVIDENCE DISTRIBUTION\n")
        f.write("-" * 80 + "\n")
        for level, count in sorted(analysis['evidence_distribution'].items()):
            pct = 100 * count / analysis['successful_queries'] if analysis['successful_queries'] > 0 else 0
            f.write(f"  {level:8s}: {count:3d} genes ({pct:5.1f}%)\n")
        f.write("\n")

        # Paper count statistics
        f.write("PAPER COUNT STATISTICS\n")
        f.write("-" * 80 + "\n")
        stats = analysis['paper_count_stats']
        f.write(f"  Min papers: {stats['min']}\n")
        f.write(f"  Max papers: {stats['max']}\n")
        f.write(f"  Mean papers: {stats['mean']:.1f}\n")
        f.write(f"  Median papers: {stats['median']}\n\n")

        # Top genes by paper count
        f.write("TOP 20 GENES BY PAPER COUNT\n")
        f.write("-" * 80 + "\n")
        sorted_genes = sorted(
            results.items(),
            key=lambda x: x[1].get("total_count", 0),
            reverse=True
        )
        for i, (gene, data) in enumerate(sorted_genes[:20], 1):
            f.write(f"{i:2d}. {gene:15s} {data.get('total_count', 0):4d} papers "
                   f"(evidence: {data.get('evidence_level', 'NONE')})\n")

        f.write("\n" + "=" * 80 + "\n")

    logger.info(f"✓ Saved text summary: {output_file}")


# ============================================================================
# CLI & MAIN
# ============================================================================

def main():
    """Main entry point with CLI argument parsing."""
    import argparse

    parser = argparse.ArgumentParser(
        description="PubMed Literature Validator for Neural ODE-OT",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Search known markers
  python pubmed_literature_validator.py \\
    --genes BDNF EGR1 ARC CAMK2A \\
    --search-type known_markers \\
    --output-dir results/

  # Search top 100 novel candidates
  python pubmed_literature_validator.py \\
    --candidates experiments/analysis/novel_candidates_ranked.csv \\
    --output-dir experiments/analysis/pubmed_results/ \\
    --top-n 100 \\
    --verbose
        """
    )

    parser.add_argument("--genes", nargs="+", help="Individual gene symbols to search")
    parser.add_argument("--candidates", help="CSV file with ranked candidates")
    parser.add_argument("--search-type", default="novel_candidates",
                       choices=["known_markers", "novel_candidates"],
                       help="Search strategy to use")
    parser.add_argument("--top-n", type=int, default=100,
                       help="For CSV input, take top N candidates")
    parser.add_argument("--output-dir", default="experiments/analysis/pubmed_results/",
                       help="Output directory for results")
    parser.add_argument("--cache", default="pubmed_cache.json",
                       help="Cache file path")
    parser.add_argument("--force-refresh", action="store_true",
                       help="Ignore cache and re-query all genes")
    parser.add_argument("--verbose", action="store_true",
                       help="Enable verbose logging")

    args = parser.parse_args()

    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)

    # Determine gene list
    gene_list = []

    if args.genes:
        gene_list = args.genes
    elif args.candidates:
        df = pd.read_csv(args.candidates)
        gene_list = df["Gene"].head(args.top_n).tolist()
        logger.info(f"Loaded {len(gene_list)} genes from {args.candidates}")
    else:
        parser.print_help()
        exit(1)

    # Run batch search
    logger.info(f"NCBI Email: {NCBI_EMAIL}")
    logger.info(f"API Key: {'Present' if NCBI_API_KEY else 'Not set'}")
    logger.info(f"Rate limit: {RATE_LIMIT_SEC:.2f} sec between requests")
    logger.info("")

    results = batch_search_genes(
        gene_list,
        search_type=args.search_type,
        cache_file=args.cache,
        force_refresh=args.force_refresh
    )

    # Analyze results
    analysis = analyze_results(results)

    # Generate reports
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    generate_csv_report(results, str(output_dir / "pubmed_search_results.csv"))
    generate_json_report(results, analysis, str(output_dir / "pubmed_detailed_results.json"))
    generate_text_summary(results, analysis, str(output_dir / "pubmed_summary.txt"))

    logger.info("")
    logger.info("=" * 80)
    logger.info("PUBMED SEARCH COMPLETE")
    logger.info("=" * 80)
    logger.info(f"Results saved to: {output_dir}")
    logger.info("")

    # Print summary
    print("\n" + "=" * 80)
    print("SUMMARY")
    print("=" * 80)
    print(f"Total genes: {analysis['total_genes']}")
    print(f"Successful: {analysis['successful_queries']}")
    print(f"Failed: {analysis['failed_queries']}")
    print("\nEvidence Distribution:")
    for level, count in sorted(analysis['evidence_distribution'].items()):
        pct = 100 * count / analysis['successful_queries'] if analysis['successful_queries'] > 0 else 0
        print(f"  {level:8s}: {count:3d} ({pct:5.1f}%)")
    print("=" * 80 + "\n")


if __name__ == "__main__":
    main()
