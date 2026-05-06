# Tier 2 Quick Start Guide
## PubMed Search, GO Enrichment & PPI Networks - Implementation Checklist

**Status**: Ready to implement  
**Estimated Duration**: 2-3 weeks  
**Difficulty**: Intermediate  

---

## 📋 Pre-Implementation Checklist

### Step 0: Environment Preparation (30 min)

- [ ] Verify pixi.toml has required packages:
  ```bash
  cd neural_ode_ot
  grep -E "gseapy|networkx|requests|pandas" pixi.toml
  ```

- [ ] Add missing dependencies (if needed):
  ```toml
  networkx = ">=3.4"
  seaborn = ">=0.14"
  pyvis = ">=0.3"
  plotly = ">=5.0"
  ```

- [ ] Update environment:
  ```bash
  pixi install
  ```

- [ ] Verify imports work:
  ```bash
  python -c "import gseapy; import networkx; import requests; print('✅ All imports OK')"
  ```

- [ ] Set NCBI email (for Entrez API):
  ```bash
  export NCBI_EMAIL="your.email@institution.edu"
  ```
  (Add to `~/.bashrc` or `~/.zshrc` for persistence)

### Step 1: Prepare Input Data (20 min)

- [ ] Locate top candidates CSV:
  ```bash
  ls -lh experiments/analysis/novel_candidates/novel_candidates_ranked.csv
  ```
  Expected: ~151 candidates, columns: Rank, Gene, Consistency_Score, etc.

- [ ] Create known markers JSON:
  ```bash
  cat > experiments/data/known_plasticity_markers.json << 'EOF'
{
  "markers": [
    "BDNF", "NTRK2", "ARC", "EGR1", "FOS", "JUN", "NPAS4",
    "CAMK2A", "CAMK2B", "SYN1", "SYN2", "SYP", "DLG4", "HOMER1",
    "SHANK3", "GRIN1", "GRIA1", "GRIA2", "GRIA3", "CREB1",
    "ATF3", "GAP43", "NEUROCAN", "NEUROPEPTIDE_Y", "VGF",
    "PSD95", "SYNAPTOBREVIN", "IQSEC2", "KALRN", "DLGAP1"
  ],
  "categories": {
    "plasticity": ["BDNF", "NTRK2", "ARC", "EGR1", "FOS", "JUN"],
    "synapse": ["SYN1", "SYN2", "SYP", "DLG4"],
    "development": ["GAP43", "NEUROCAN"],
    "aging_stress": ["ATF3", "VGF"],
    "glia_inflammation": ["IL6", "TNF"]
  }
}
EOF
  ```

- [ ] Verify output directories:
  ```bash
  mkdir -p experiments/analysis/{pubmed_results,go_enrichment,ppi_networks,tier2_integrated_report}
  ls experiments/analysis/
  ```

---

## 🎯 Module Implementation Order

### Phase 1: Module 1 - PubMed Search (Week 1)

**File to create**: `experiments/tools/pubmed_search.py`

**Code scaffold**:
```python
#!/usr/bin/env python3
"""
Tier 2-1: PubMed Automated Search Module
=======================================
Validates known markers and novel candidates against neuroplasticity literature.
"""

from Bio import Entrez
import requests
import json
import time
import pandas as pd
from pathlib import Path
from typing import Dict, List, Optional
import logging

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# ============================================================================
# Configuration
# ============================================================================

NCBI_EMAIL = "your.email@institution.edu"  # CHANGE THIS
Entrez.email = NCBI_EMAIL
Entrez.tool = "NeuralODE_OT_Tier2"

# Optional: Set API key for higher rate limits
# Entrez.api_key = "your_api_key_here"

PUBMED_SEARCH_PARAMS = {
    "known_markers": {
        "query_template": "{gene} AND (neuroplasticity OR synaptic plasticity OR "
                         "neurodevelopment OR lifespan neurodevelopment OR brain development)",
        "expected_min_papers": 20,
        "importance": "high"
    },
    "novel_candidates": {
        "query_template": "{gene} AND (brain OR neural OR neuron OR synapse OR development)",
        "expected_min_papers": 1,
        "importance": "medium"
    }
}

# ============================================================================
# Core PubMed Functions
# ============================================================================

def search_pubmed(gene_name: str, search_type: str = "novel_candidates",
                  max_results: int = 100, retries: int = 3) -> Dict:
    """
    Search PubMed for papers related to a gene.
    
    Args:
        gene_name: Official gene symbol (e.g., "SIRT3")
        search_type: "known_markers" or "novel_candidates"
        max_results: Max papers to fetch
        retries: Number of retry attempts on API failure
    
    Returns:
        {
            "gene": "SIRT3",
            "search_type": "known_markers",
            "query": "SIRT3 AND (neuroplasticity OR...)",
            "total_count": 125,
            "papers": [
                {
                    "pmid": 12345678,
                    "title": "...",
                    "year": 2023,
                    "journal": "Nature Neuroscience"
                },
                ...
            ],
            "status": "success" or "error",
            "message": "..."
        }
    """
    params = PUBMED_SEARCH_PARAMS[search_type]
    query = params["query_template"].format(gene=gene_name)
    
    logger.info(f"Searching PubMed for: {gene_name}")
    
    for attempt in range(retries):
        try:
            # Search
            handle = Entrez.esearch(db="pubmed", term=query, 
                                   retmax=max_results, rettype="json")
            search_result = json.loads(handle.read().decode("utf-8"))
            handle.close()
            
            total_count = int(search_result["esearchresult"]["count"])
            pubmed_ids = search_result["esearchresult"].get("idlist", [])[:max_results]
            
            # Fetch details
            papers = []
            if pubmed_ids:
                papers = fetch_pubmed_details(pubmed_ids)
            
            return {
                "gene": gene_name,
                "search_type": search_type,
                "query": query,
                "total_count": total_count,
                "papers_fetched": len(papers),
                "papers": papers,
                "status": "success"
            }
        
        except Exception as e:
            if attempt < retries - 1:
                wait_time = 2 ** attempt  # Exponential backoff
                logger.warning(f"Attempt {attempt+1} failed, retrying in {wait_time}s: {e}")
                time.sleep(wait_time)
            else:
                logger.error(f"All {retries} attempts failed for {gene_name}: {e}")
                return {
                    "gene": gene_name,
                    "status": "error",
                    "message": str(e)
                }
    
    # Rate limiting: ~3 requests per second
    time.sleep(0.35)
    
    return None


def fetch_pubmed_details(pubmed_ids: List[str]) -> List[Dict]:
    """
    Fetch full details for PubMed IDs using Entrez efetch.
    """
    if not pubmed_ids:
        return []
    
    try:
        id_str = ",".join(pubmed_ids)
        handle = Entrez.efetch(db="pubmed", id=id_str, rettype="json")
        result = json.loads(handle.read().decode("utf-8"))
        handle.close()
        
        papers = []
        for article in result.get("result", {}).get("uids", []):
            article_data = result["result"].get(article, {})
            
            # Extract metadata
            paper = {
                "pmid": article,
                "title": article_data.get("title", "N/A"),
                "year": article_data.get("pubdate", "N/A")[:4],
                "journal": article_data.get("source", "N/A"),
                "authors": article_data.get("authors", [])[:3]  # First 3 authors
            }
            papers.append(paper)
        
        return papers
    
    except Exception as e:
        logger.error(f"Error fetching details: {e}")
        return []


def batch_search_genes(gene_list: List[str], search_type: str = "novel_candidates",
                      cache_file: str = "pubmed_cache.json") -> Dict[str, Dict]:
    """
    Search multiple genes with caching.
    """
    # Load existing cache
    cache = {}
    cache_path = Path(cache_file)
    if cache_path.exists():
        with open(cache_path) as f:
            cache = json.load(f)
    
    results = {}
    
    for i, gene in enumerate(gene_list):
        if gene in cache:
            logger.info(f"[{i+1}/{len(gene_list)}] {gene} (cached)")
            results[gene] = cache[gene]
        else:
            logger.info(f"[{i+1}/{len(gene_list)}] Querying {gene}...")
            result = search_pubmed(gene, search_type=search_type)
            results[gene] = result
            
            # Update cache
            cache[gene] = result
            with open(cache_path, "w") as f:
                json.dump(cache, f, indent=2)
    
    return results


# ============================================================================
# Analysis & Reporting
# ============================================================================

def generate_literature_report(results: Dict[str, Dict], output_dir: str) -> None:
    """
    Generate CSV and JSON reports from search results.
    """
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    # Convert to DataFrame for CSV export
    rows = []
    for gene, data in results.items():
        rows.append({
            "Gene": gene,
            "Status": data.get("status", "unknown"),
            "Total_Papers": data.get("total_count", 0),
            "Papers_Fetched": data.get("papers_fetched", 0),
            "Message": data.get("message", "")
        })
    
    df = pd.DataFrame(rows)
    csv_path = output_path / "pubmed_search_results.csv"
    df.to_csv(csv_path, index=False)
    logger.info(f"✅ Saved to {csv_path}")
    
    # Save full JSON
    json_path = output_path / "pubmed_detailed_results.json"
    with open(json_path, "w") as f:
        json.dump(results, f, indent=2, default=str)
    logger.info(f"✅ Saved to {json_path}")


# ============================================================================
# CLI Entry Point
# ============================================================================

if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="PubMed Literature Search")
    parser.add_argument("--genes", required=True, nargs="+", help="Gene symbols to search")
    parser.add_argument("--search-type", default="novel_candidates",
                       choices=["known_markers", "novel_candidates"])
    parser.add_argument("--output-dir", default="experiments/analysis/pubmed_results/")
    parser.add_argument("--cache", default="pubmed_cache.json")
    
    args = parser.parse_args()
    
    logger.info(f"Searching {len(args.genes)} genes...")
    results = batch_search_genes(args.genes, search_type=args.search_type, 
                                cache_file=args.cache)
    
    generate_literature_report(results, args.output_dir)
    
    logger.info("✅ PubMed search complete!")
```

**Testing**:
```bash
# Test with 5 known markers
python experiments/tools/pubmed_search.py \
  --genes BDNF EGR1 ARC FOS JUN \
  --search-type known_markers \
  --output-dir experiments/analysis/pubmed_results/

# Should return: >20 papers per gene
```

**Checkpoint**: By end of Week 1, you should have:
- [ ] `pubmed_search.py` runs without errors
- [ ] `experiments/analysis/pubmed_results/pubmed_search_results.csv` generated
- [ ] `pubmed_cache.json` with ~50 genes cached
- [ ] All known markers show >20 papers (validation)

---

### Phase 2: Module 2 - GO Enrichment (Week 2)

**File to create**: `experiments/tools/go_enrichment.py`

**Code scaffold**:
```python
#!/usr/bin/env python3
"""
Tier 2-2: Gene Ontology Enrichment Module
=========================================
Identifies enriched GO terms in novel candidates.
"""

import gseapy
import pandas as pd
import json
from pathlib import Path
from typing import Dict, List
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# ============================================================================
# Configuration
# ============================================================================

GO_DATABASES = [
    "GO_Biological_Process_2021",
    "GO_Cellular_Component_2021", 
    "GO_Molecular_Function_2021",
    "KEGG_2019_Human",
    "Reactome_2022"
]

# ============================================================================
# Core GO Functions
# ============================================================================

def read_candidate_genes(csv_file: str, top_n: int = 50) -> List[str]:
    """
    Read top N candidate genes from ranked CSV.
    """
    df = pd.read_csv(csv_file)
    genes = df["Gene"].head(top_n).tolist()
    logger.info(f"✅ Loaded {len(genes)} genes from {csv_file}")
    return genes


def run_enrichr(gene_list: List[str], gene_set_name: str,
               database: str = "GO_Biological_Process_2021") -> Dict:
    """
    Run enrichment analysis using gseapy Enrichr.
    """
    logger.info(f"Running {gene_set_name} enrichment ({database})...")
    
    try:
        # Run enrichment
        results = gseapy.enrichr(gene_list=gene_list, 
                                gene_sets=database,
                                outdir="temp_enrichr",
                                cutoff=0.05)
        
        # Extract results
        if hasattr(results, 'results'):
            enrichment_df = results.results
        else:
            enrichment_df = results
        
        logger.info(f"✅ Found {len(enrichment_df)} enriched terms")
        
        return {
            "gene_set": gene_set_name,
            "database": database,
            "input_genes": len(gene_list),
            "enriched_terms": len(enrichment_df),
            "results": enrichment_df.to_dict(orient="records")
        }
    
    except Exception as e:
        logger.error(f"Error in enrichment: {e}")
        return {"error": str(e)}


def run_multi_enrichment(gene_list: List[str], output_dir: str) -> Dict:
    """
    Run enrichment across multiple databases.
    """
    all_results = {}
    
    for database in GO_DATABASES:
        result = run_enrichr(gene_list, f"top_candidates_{database}", database)
        all_results[database] = result
    
    return all_results


def analyze_convergence(all_results: Dict) -> Dict:
    """
    Analyze which pathways appear across multiple databases.
    """
    pathway_counts = {}
    
    for database, result in all_results.items():
        if "results" in result:
            for term_dict in result["results"]:
                term_name = term_dict.get("Term", "Unknown")
                pathway_counts[term_name] = pathway_counts.get(term_name, 0) + 1
    
    # Sort by convergence
    convergent_pathways = sorted(pathway_counts.items(), 
                                 key=lambda x: x[1], reverse=True)
    
    logger.info(f"✅ Top converged pathways:")
    for pathway, count in convergent_pathways[:10]:
        logger.info(f"  {pathway}: {count} databases")
    
    return dict(convergent_pathways[:20])


# ============================================================================
# Visualization
# ============================================================================

def plot_enrichment_barplot(result: Dict, output_file: str) -> None:
    """
    Create barplot of top enriched terms.
    """
    try:
        import matplotlib.pyplot as plt
        
        df = pd.DataFrame(result["results"])
        if df.empty:
            logger.warning("No enrichment results to plot")
            return
        
        # Sort by p-value
        df_top = df.nsmallest(15, "Adjusted P-value")
        
        fig, ax = plt.subplots(figsize=(10, 6))
        ax.barh(df_top["Term"], -np.log10(df_top["Adjusted P-value"]))
        ax.set_xlabel("-log10(Adjusted p-value)")
        ax.set_title(f"Top Enriched GO Terms")
        plt.tight_layout()
        plt.savefig(output_file, dpi=300, bbox_inches="tight")
        logger.info(f"✅ Saved plot to {output_file}")
        plt.close()
    
    except ImportError:
        logger.warning("matplotlib not available for plotting")


# ============================================================================
# Reporting
# ============================================================================

def generate_enrichment_report(all_results: Dict, convergent_pathways: Dict,
                             output_dir: str) -> None:
    """
    Generate comprehensive enrichment report.
    """
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    # Save individual database results
    for database, result in all_results.items():
        if "results" in result:
            df = pd.DataFrame(result["results"])
            csv_file = output_path / f"enrichment_{database}.csv"
            df.to_csv(csv_file, index=False)
    
    # Save convergence analysis
    convergence_file = output_path / "convergent_pathways.json"
    with open(convergence_file, "w") as f:
        json.dump(convergent_pathways, f, indent=2)
    
    logger.info(f"✅ Report saved to {output_dir}")


# ============================================================================
# CLI Entry Point
# ============================================================================

if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="GO Term Enrichment Analysis")
    parser.add_argument("--candidates-csv", required=True,
                       help="Path to novel_candidates_ranked.csv")
    parser.add_argument("--output-dir", default="experiments/analysis/go_enrichment/")
    parser.add_argument("--top-n", type=int, default=50)
    
    args = parser.parse_args()
    
    # Load genes
    genes = read_candidate_genes(args.candidates_csv, top_n=args.top_n)
    
    # Run enrichment
    logger.info("Running GO enrichment...")
    results = run_multi_enrichment(genes, args.output_dir)
    
    # Analyze convergence
    convergent = analyze_convergence(results)
    
    # Generate report
    generate_enrichment_report(results, convergent, args.output_dir)
    
    logger.info("✅ GO enrichment complete!")
```

**Testing**:
```bash
python experiments/tools/go_enrichment.py \
  --candidates-csv experiments/analysis/novel_candidates/novel_candidates_ranked.csv \
  --output-dir experiments/analysis/go_enrichment/ \
  --top-n 50
```

**Checkpoint**: By end of Week 2, you should have:
- [ ] `go_enrichment.py` runs without errors
- [ ] `experiments/analysis/go_enrichment/enrichment_*.csv` files generated
- [ ] `convergent_pathways.json` created
- [ ] Enrichment includes synaptic plasticity, mitochondrial terms

---

### Phase 3: Module 3 - PPI Network (Week 2-3)

**File to create**: `experiments/tools/ppi_network_analysis.py`

**Code scaffold**:
```python
#!/usr/bin/env python3
"""
Tier 2-3: Protein-Protein Interaction Network Analysis
=====================================================
Builds and analyzes PPI networks using STRING database.
"""

import networkx as nx
import requests
import json
import pandas as pd
from pathlib import Path
from typing import Dict, List, Tuple
import logging
import time

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# ============================================================================
# Configuration
# ============================================================================

STRING_API_URL = "https://string-db.org/api/json/network"
STRING_SCORE_THRESHOLD = 0.4
SPECIES_ID = 9606  # Homo sapiens

# ============================================================================
# STRING Database Functions
# ============================================================================

def query_string_db(gene_list: List[str], 
                   score_threshold: float = STRING_SCORE_THRESHOLD,
                   max_retries: int = 3) -> Dict:
    """
    Query STRING database for protein-protein interactions.
    """
    logger.info(f"Querying STRING DB for {len(gene_list)} genes...")
    
    # Format: space-separated or newline-separated gene symbols
    identifiers = "\n".join(gene_list)
    
    params = {
        "identifiers": identifiers,
        "species": SPECIES_ID,
        "required_score": int(score_threshold * 1000),  # STRING uses 0-1000 scale
        "add_nodes": "0"  # Only requested genes
    }
    
    for attempt in range(max_retries):
        try:
            response = requests.post(STRING_API_URL, data=params, timeout=10)
            response.raise_for_status()
            
            data = response.json()
            logger.info(f"✅ Retrieved {len(data)} interactions")
            return {"interactions": data, "status": "success"}
        
        except Exception as e:
            if attempt < max_retries - 1:
                wait_time = 2 ** attempt
                logger.warning(f"Attempt {attempt+1} failed, retrying in {wait_time}s: {e}")
                time.sleep(wait_time)
            else:
                logger.error(f"All attempts failed: {e}")
                return {"status": "error", "message": str(e)}
    
    return None


# ============================================================================
# Network Construction
# ============================================================================

def build_ppi_network(interactions: List[Dict], 
                     gene_metadata: Dict = None) -> nx.Graph:
    """
    Build NetworkX graph from STRING interactions.
    """
    G = nx.Graph()
    
    logger.info("Building network graph...")
    
    for interaction in interactions:
        protein_a = interaction.get("preferredName_a")
        protein_b = interaction.get("preferredName_b")
        score = interaction.get("score", 0)
        
        if not (protein_a and protein_b):
            continue
        
        # Add nodes
        G.add_node(protein_a)
        G.add_node(protein_b)
        
        # Add edge with weight
        G.add_edge(protein_a, protein_b, weight=score)
    
    logger.info(f"✅ Built network: {len(G.nodes())} nodes, {len(G.edges())} edges")
    return G


# ============================================================================
# Network Analysis
# ============================================================================

def compute_network_metrics(G: nx.Graph) -> Dict:
    """
    Compute topological metrics.
    """
    logger.info("Computing network metrics...")
    
    metrics = {
        "num_nodes": len(G.nodes()),
        "num_edges": len(G.edges()),
        "density": nx.density(G),
        "diameter": nx.diameter(G) if nx.is_connected(G) else "N/A",
        "avg_clustering": nx.average_clustering(G),
        "num_components": nx.number_connected_components(G)
    }
    
    logger.info(f"  Nodes: {metrics['num_nodes']}")
    logger.info(f"  Edges: {metrics['num_edges']}")
    logger.info(f"  Density: {metrics['density']:.3f}")
    
    return metrics


def compute_centrality(G: nx.Graph) -> Dict[str, Dict]:
    """
    Compute centrality measures for all nodes.
    """
    logger.info("Computing centrality measures...")
    
    degree_cent = nx.degree_centrality(G)
    betweenness_cent = nx.betweenness_centrality(G)
    eigenvector_cent = nx.eigenvector_centrality(G, max_iter=1000)
    
    centrality_scores = {}
    for gene in G.nodes():
        centrality_scores[gene] = {
            "degree_centrality": degree_cent[gene],
            "betweenness_centrality": betweenness_cent[gene],
            "eigenvector_centrality": eigenvector_cent[gene],
            "degree": dict(G.degree())[gene]
        }
    
    return centrality_scores


def detect_communities(G: nx.Graph) -> Dict:
    """
    Detect network communities using greedy modularity optimization.
    """
    logger.info("Detecting communities...")
    
    try:
        from networkx.algorithms import community
        communities = list(community.greedy_modularity_communities(G))
    except:
        # Fallback: simple connected components
        communities = [set(c) for c in nx.connected_components(G)]
    
    logger.info(f"✅ Found {len(communities)} communities")
    
    community_dict = {}
    for i, comm in enumerate(communities):
        community_dict[i] = {
            "members": list(comm),
            "size": len(comm)
        }
    
    return community_dict


# ============================================================================
# Ranking & Analysis
# ============================================================================

def rank_by_network_centrality(centrality_scores: Dict,
                              candidates: List[str]) -> pd.DataFrame:
    """
    Rank candidates by network centrality.
    """
    rows = []
    for gene in candidates:
        if gene in centrality_scores:
            scores = centrality_scores[gene]
            rows.append({
                "Gene": gene,
                "Degree": scores["degree"],
                "Degree_Centrality": scores["degree_centrality"],
                "Betweenness_Centrality": scores["betweenness_centrality"],
                "Eigenvector_Centrality": scores["eigenvector_centrality"]
            })
    
    df = pd.DataFrame(rows)
    df = df.sort_values("Betweenness_Centrality", ascending=False)
    
    return df


# ============================================================================
# Visualization
# ============================================================================

def export_network_graphml(G: nx.Graph, output_file: str) -> None:
    """
    Export network as GraphML for visualization in Cytoscape/Gephi.
    """
    nx.write_graphml(G, output_file)
    logger.info(f"✅ Exported network to {output_file}")


def visualize_network_html(G: nx.Graph, centrality_scores: Dict,
                          output_file: str) -> None:
    """
    Create interactive HTML visualization using pyvis.
    """
    try:
        from pyvis.network import Network
        
        logger.info("Creating interactive visualization...")
        
        net = Network(directed=False, height="750px", width="100%")
        
        # Add nodes
        for node in G.nodes():
            size = 10 + centrality_scores[node]["degree"] * 5
            net.add_node(node, title=node, size=size)
        
        # Add edges
        for edge in G.edges():
            net.add_edge(*edge)
        
        net.show(output_file)
        logger.info(f"✅ Saved interactive visualization to {output_file}")
    
    except ImportError:
        logger.warning("pyvis not available for HTML visualization")


# ============================================================================
# Reporting
# ============================================================================

def generate_network_report(G: nx.Graph, metrics: Dict, centrality: Dict,
                           communities: Dict, output_dir: str) -> None:
    """
    Generate comprehensive network analysis report.
    """
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    # Export graph
    export_network_graphml(G, str(output_path / "network_graph.graphml"))
    
    # Save metrics
    metrics_file = output_path / "network_metrics.json"
    with open(metrics_file, "w") as f:
        json.dump(metrics, f, indent=2)
    
    # Save centrality scores
    centrality_file = output_path / "centrality_scores.json"
    with open(centrality_file, "w") as f:
        json.dump(centrality, f, indent=2, default=str)
    
    # Save communities
    communities_file = output_path / "communities.json"
    with open(communities_file, "w") as f:
        json.dump(communities, f, indent=2)
    
    logger.info(f"✅ Network report saved to {output_dir}")


# ============================================================================
# CLI Entry Point
# ============================================================================

if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="PPI Network Analysis")
    parser.add_argument("--candidates-csv", required=True)
    parser.add_argument("--top-n", type=int, default=50)
    parser.add_argument("--output-dir", default="experiments/analysis/ppi_networks/")
    parser.add_argument("--make-plots", action="store_true")
    
    args = parser.parse_args()
    
    # Load genes
    df = pd.read_csv(args.candidates_csv)
    genes = df["Gene"].head(args.top_n).tolist()
    
    # Query STRING
    result = query_string_db(genes)
    if result["status"] != "success":
        logger.error("Failed to query STRING DB")
        exit(1)
    
    # Build network
    G = build_ppi_network(result["interactions"])
    
    # Analyze
    metrics = compute_network_metrics(G)
    centrality = compute_centrality(G)
    communities = detect_communities(G)
    
    # Rank candidates
    ranking = rank_by_network_centrality(centrality, genes)
    ranking.to_csv(f"{args.output_dir}/network_ranking.csv", index=False)
    
    # Visualize
    if args.make_plots:
        visualize_network_html(G, centrality, f"{args.output_dir}/network.html")
    
    # Report
    generate_network_report(G, metrics, centrality, communities, args.output_dir)
    
    logger.info("✅ PPI network analysis complete!")
```

**Testing**:
```bash
python experiments/tools/ppi_network_analysis.py \
  --candidates-csv experiments/analysis/novel_candidates/novel_candidates_ranked.csv \
  --output-dir experiments/analysis/ppi_networks/ \
  --top-n 50 \
  --make-plots
```

**Checkpoint**: By end of Week 3, you should have:
- [ ] `ppi_network_analysis.py` runs without errors
- [ ] `experiments/analysis/ppi_networks/network_graph.graphml` created
- [ ] `network_ranking.csv` generated
- [ ] `network.html` interactive visualization created

---

### Phase 4: Integration Module (Week 3)

**File to create**: `experiments/tools/tier2_integration.py`

**Simplified scaffold**:
```python
#!/usr/bin/env python3
"""
Tier 2-4: Biological Integration Module
========================================
Combines PubMed, GO, and PPI results into unified ranking.
"""

import json
import pandas as pd
from pathlib import Path
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def integrate_scores(candidates_csv: str, pubmed_json: str, 
                    go_json: str, ppi_csv: str, output_dir: str) -> None:
    """
    Integrate all module results into final ranking.
    """
    logger.info("Integrating Tier 2 results...")
    
    # Load data
    df_candidates = pd.read_csv(candidates_csv).set_index("Gene")
    df_ppi = pd.read_csv(ppi_csv).set_index("Gene")
    
    with open(pubmed_json) as f:
        pubmed_data = json.load(f)
    
    with open(go_json) as f:
        go_data = json.load(f)
    
    # Normalize scores to 0-1
    df_candidates["original_score_norm"] = (df_candidates["Consistency_Score"] / 
                                            df_candidates["Consistency_Score"].max())
    df_ppi["network_score_norm"] = (df_ppi["Betweenness_Centrality"] / 
                                    df_ppi["Betweenness_Centrality"].max())
    
    # Add PubMed scores
    pubmed_scores = {}
    for gene, data in pubmed_data.items():
        if data.get("status") == "success":
            count = data.get("total_count", 0)
            score = min(count / 100, 1.0)  # Normalize: cap at 100 papers
            pubmed_scores[gene] = score
        else:
            pubmed_scores[gene] = 0.0
    
    # Add GO scores (simple: presence in enrichment)
    go_scores = {}
    for gene in df_candidates.index:
        go_scores[gene] = 0.5  # Placeholder
    
    # Create integrated ranking
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    integrated = []
    for gene in df_candidates.index:
        if gene in df_ppi.index:
            orig = df_candidates.loc[gene, "original_score_norm"]
            pub = pubmed_scores.get(gene, 0)
            go = go_scores.get(gene, 0)
            net = df_ppi.loc[gene, "network_score_norm"]
            
            # Weighted combination
            combined = (0.25 * orig + 0.25 * pub + 0.25 * go + 0.25 * net)
            
            integrated.append({
                "Gene": gene,
                "Original_Score": df_candidates.loc[gene, "Consistency_Score"],
                "PubMed_Score": pub,
                "GO_Score": go,
                "Network_Score": net,
                "Combined_Score": combined
            })
    
    df_integrated = pd.DataFrame(integrated)
    df_integrated = df_integrated.sort_values("Combined_Score", ascending=False)
    
    # Save
    output_csv = output_path / "integrated_ranking.csv"
    df_integrated.to_csv(output_csv, index=False)
    logger.info(f"✅ Saved integrated ranking to {output_csv}")
    
    # Top 15
    logger.info("\n📊 Top 15 Candidates (Integrated Ranking):")
    print(df_integrated.head(15).to_string(index=False))

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--candidates-csv", required=True)
    parser.add_argument("--pubmed-json", required=True)
    parser.add_argument("--go-json", required=True)
    parser.add_argument("--ppi-csv", required=True)
    parser.add_argument("--output-dir", default="experiments/analysis/tier2_integrated_report/")
    
    args = parser.parse_args()
    integrate_scores(args.candidates_csv, args.pubmed_json, args.go_json, 
                    args.ppi_csv, args.output_dir)
```

---

## 🚀 Execution Plan

### Week 1
```bash
cd neural_ode_ot

# Day 1-2: Setup & test
python -c "from Bio import Entrez; Entrez.email='test@test.com'; print('✅')"

# Day 3-5: PubMed module
python experiments/tools/pubmed_search.py \
  --genes BDNF EGR1 SIRT3 MPV17 ZNF391 \
  --output-dir experiments/analysis/pubmed_results/
```

### Week 2
```bash
# Days 1-3: GO Enrichment
python experiments/tools/go_enrichment.py \
  --candidates-csv experiments/analysis/novel_candidates/novel_candidates_ranked.csv \
  --output-dir experiments/analysis/go_enrichment/

# Days 3-5: PPI Networks
python experiments/tools/ppi_network_analysis.py \
  --candidates-csv experiments/analysis/novel_candidates/novel_candidates_ranked.csv \
  --output-dir experiments/analysis/ppi_networks/ \
  --make-plots
```

### Week 3
```bash
# Integration
python experiments/tools/tier2_integration.py \
  --candidates-csv experiments/analysis/novel_candidates/novel_candidates_ranked.csv \
  --pubmed-json experiments/analysis/pubmed_results/pubmed_detailed_results.json \
  --go-json experiments/analysis/go_enrichment/convergent_pathways.json \
  --ppi-csv experiments/analysis/ppi_networks/network_ranking.csv \
  --output-dir experiments/analysis/tier2_integrated_report/
```

---

## ✅ Validation Checklist

### Module 1: PubMed
- [ ] Known markers: ≥20 papers each
- [ ] Novel candidates: ≥1 paper each
- [ ] Cache working (no re-queries)
- [ ] CSV generated with all genes

### Module 2: GO
- [ ] ≥5 enriched terms per database
- [ ] Synaptic plasticity in top terms
- [ ] Convergence file created
- [ ] No errors on large gene lists

### Module 3: PPI
- [ ] Network has 50-150 nodes
- [ ] Network has 100-500 edges
- [ ] Centrality computed for all genes
- [ ] HTML visualization renders

### Integration
- [ ] Final ranking CSV created
- [ ] Combined score correlates with original (R > 0.5)
- [ ] Top 15 candidates shown
- [ ] Report markdown generated

---

## 📊 Expected Results by End of Tier 2

1. **Top 10 candidates** with unified biological support
2. **Literature validation** showing 40-100+ papers per top candidate
3. **Enriched pathways** including:
   - Synaptic plasticity (30-40% of candidates)
   - Mitochondrial function (20-30%)
   - Stress response (20%)
4. **PPI network** showing:
   - 2-3 major communities
   - Known markers clustered together
   - Novel candidates connected within 2-3 hops
5. **Comprehensive report** ready for biologist review

---

**Ready to start? Begin with Phase 1 (PubMed) and follow the weekly milestones!**