# Tier 2 Computational Biology Analysis Plan
## PubMed Search, GO Enrichment & Protein-Protein Interaction Networks

**Status**: Planning & Implementation Guide  
**Target Timeline**: 2-3 weeks  
**Scope**: Integration of literature validation, functional enrichment, and network analysis

---

## Table of Contents
1. [Overview](#overview)
2. [Architecture](#architecture)
3. [Module 1: PubMed Automated Search](#module-1-pubmed-automated-search)
4. [Module 2: GO Term Enrichment](#module-2-go-term-enrichment)
5. [Module 3: Protein-Protein Interaction Networks](#module-3-protein-protein-interaction-networks)
6. [Integration Strategy](#integration-strategy)
7. [Data Flow Diagram](#data-flow-diagram)
8. [Implementation Timeline](#implementation-timeline)
9. [Expected Outputs](#expected-outputs)
10. [Dependencies & Resources](#dependencies--resources)

---

## Overview

### Objectives
- **Literature Validation**: Systematically search PubMed for evidence linking novel candidates and known markers to neuroplasticity, development, and lifespan
- **Functional Enrichment**: Identify biological processes and pathways enriched in top candidates using GO terms
- **Network Analysis**: Map protein-protein interactions to discover mechanistic connections between novel and known markers

### Integration with Tier 1-2 Results
- Input: Top 100 novel candidates from `novel_candidates_ranked.csv` + 37 known markers
- Output: Enriched metadata JSON files, ranked by literature support and biological coherence
- Success Metric: Identify 10-15 high-confidence candidates with strong biological support for wet-lab validation

---

## Architecture

### Module Organization
```
experiments/tools/
├── pubmed_search.py              [NEW] Literature mining via Entrez API
├── go_enrichment.py              [NEW] GO term enrichment (gseapy wrapper)
├── ppi_network_analysis.py       [NEW] STRING DB + networkx integration
├── biological_integration.py     [NEW] Cross-module data fusion
└── tier2_runner.py               [NEW] Orchestration & reporting

experiments/analysis/
├── pubmed_results/               [NEW] Literature evidence storage
│   ├── candidate_papers.json
│   ├── known_marker_papers.json
│   └── pubmed_metadata.json
├── go_enrichment/                [NEW] GO analysis outputs
│   ├── go_results.json
│   ├── go_plots/
│   └── enrichment_summary.csv
├── ppi_networks/                 [NEW] Network analysis outputs
│   ├── network_graph.graphml
│   ├── network_metrics.json
│   ├── network_visualization.html
│   └── network_clusters.json
└── tier2_integrated_report/      [NEW] Combined results
    └── comprehensive_biology_report.md
```

---

## Module 1: PubMed Automated Search

### 1.1 Overview
Systematically search PubMed for:
- Literature evidence for novel candidates
- Known marker validation (cross-reference with literature)
- Emerging connections to neuroplasticity, development, aging

### 1.2 Implementation: `pubmed_search.py`

#### Dependencies
```python
from Bio import Entrez
import requests
import json
import pandas as pd
from collections import defaultdict
```

#### Core Functions

**Function 1: Search PubMed via Entrez API**
```python
def search_pubmed(gene_name: str, keywords: List[str] = None, 
                  max_results: int = 50, retries: int = 3) -> Dict:
    """
    Search PubMed for papers related to a gene and biological keywords.
    
    Args:
        gene_name: Official gene symbol (e.g., "SIRT3")
        keywords: Biology terms (default: ["neuroplasticity", "neurodevelopment", 
                                           "lifespan", "brain", "neural"])
        max_results: Maximum papers to retrieve per search
        retries: Number of API retry attempts
    
    Returns:
        {
            "gene": "SIRT3",
            "search_term": "SIRT3 AND (neuroplasticity OR brain)",
            "pubmed_ids": [12345678, 87654321, ...],
            "count": 125,
            "papers": [
                {
                    "pmid": 12345678,
                    "title": "SIRT3 in neural aging...",
                    "abstract": "...",
                    "authors": "Smith J, et al.",
                    "year": 2023,
                    "journal": "Nature Neuroscience"
                },
                ...
            ]
        }
    
    Entrez API Notes:
    - Requires email: Set Entrez.email = "your@email.com"
    - Rate limit: 3 requests/second without API key
    - Set Entrez.api_key for higher limits
    """
    pass

def fetch_pubmed_details(pubmed_ids: List[int], retries: int = 3) -> List[Dict]:
    """
    Fetch full details (title, abstract, authors, year) for PubMed IDs.
    Uses Entrez efetch.
    """
    pass

def extract_keywords_from_abstract(abstract: str) -> List[str]:
    """
    Extract neurobiology-relevant keywords from abstract.
    Keywords: plasticity, development, aging, mitochondria, stress, synapse, etc.
    """
    pass
```

**Function 2: Batch Search & Caching**
```python
def batch_search_genes(gene_list: List[str], keywords: List[str] = None,
                       cache_file: str = "pubmed_cache.json", 
                       force_refresh: bool = False) -> Dict[str, Dict]:
    """
    Search multiple genes, with caching to minimize API calls.
    
    Args:
        gene_list: List of gene symbols
        cache_file: Path to persistent cache (JSON)
        force_refresh: Bypass cache if True
    
    Returns:
        {
            "SIRT3": {results},
            "MPV17": {results},
            ...
        }
    
    Strategy:
    1. Check cache for existing results
    2. For missing genes, query PubMed
    3. Update cache file after each gene
    4. Add exponential backoff for rate limiting
    """
    pass

def score_relevance(pubmed_result: Dict) -> float:
    """
    Score papers 0-1 for relevance to neuroplasticity/development.
    
    Scoring criteria:
    - Title contains key terms (neural, brain, development, plasticity): +0.3
    - Abstract contains relevant keywords: +0.3
    - Journal is neuroscience-focused: +0.2
    - Year is recent (2018+): +0.2
    - Mentions multiple related genes: +0.1
    """
    pass
```

**Function 3: Reporting**
```python
def generate_pubmed_report(search_results: Dict[str, Dict], 
                          output_dir: str) -> Dict:
    """
    Generate summary of literature evidence per gene.
    
    Output: candidate_literature_evidence.json
    ```json
    {
        "SIRT3": {
            "total_papers": 125,
            "relevant_papers": 42,
            "relevance_score": 0.82,
            "top_papers": [
                {
                    "pmid": 12345678,
                    "relevance": 0.95,
                    "title": "...",
                    "evidence_keywords": ["mitochondrial", "stress", "aging"]
                }
            ],
            "associated_genes": ["SIRT1", "FOXO3", "PRKAA2"],
            "emerging_connections": ["NAD+ metabolism", "circadian rhythm"]
        },
        ...
    }
    ```
    """
    pass
```

#### Command-Line Interface
```bash
python pubmed_search.py \
    --candidates experiments/analysis/novel_candidates/novel_candidates_ranked.csv \
    --known-markers experiments/known_markers.json \
    --output-dir experiments/analysis/pubmed_results/ \
    --max-results 100 \
    --cache pubmed_cache.json \
    --verbose
```

#### API Key Management
**IMPORTANT**: Do NOT hardcode API keys.
- Store Entrez email in `~/.ncbi/entrez_settings` or environment variable
- Optional: Use Entrez API key (register at NCBI) for higher rate limits
- If not available, use public rate limits (3 req/sec)

---

## Module 2: GO Term Enrichment

### 2.1 Overview
Identify enriched Gene Ontology terms in:
1. **Top novel candidates** (e.g., top 50 ranked by consistency)
2. **Candidates by cluster** (biological process, molecular function, cellular component)
3. **Compare to known markers** (validate expected enrichment)

### 2.2 Implementation: `go_enrichment.py`

#### Dependencies
```python
import gseapy
from gseapy import enrichr, prerank
import pandas as pd
import json
```

#### Core Functions

**Function 1: Prepare Gene Sets**
```python
def prepare_candidate_genesets(novel_candidates_csv: str, 
                               known_markers_json: str,
                               rank_cutoff: int = 50) -> Dict[str, List[str]]:
    """
    Prepare multiple gene sets for enrichment analysis.
    
    Returns:
    {
        "top_candidates": ["SIRT3", "MPV17", ...],  # Top 50 by consistency
        "high_confidence": ["SIRT3", "MPV17", ...],  # Confidence score > 0.7
        "mitochondrial_cluster": [...],
        "known_markers": ["BDNF", "ARC", ...]
    }
    
    Strategy:
    - Top candidates: rank by consistency_score
    - High confidence: rank by (consistency * best_rank_percentile * mean_trajectory_variance)
    - Cluster-based: if clustering available from experiments
    """
    pass

def filter_pseudogenes(gene_list: List[str]) -> List[str]:
    """
    Remove pseudogenes and non-coding RNA from enrichment input.
    Uses NCBI gene type classification or heuristics (e.g., names containing "RP11-").
    """
    pass
```

**Function 2: GO Enrichment via gseapy**
```python
def run_go_enrichment(gene_list: List[str], gene_set_name: str,
                      database: str = "GO_Biological_Process_2021",
                      output_dir: str = "go_enrichment") -> Dict:
    """
    Run GO enrichment using gseapy (Enrichr backend).
    
    Args:
        gene_list: List of gene symbols
        gene_set_name: Name for this analysis (e.g., "top_candidates")
        database: GO category (GO_BP, GO_CC, GO_MF, KEGG, Reactome, etc.)
    
    Returns:
    {
        "gene_set": "top_candidates",
        "database": "GO_Biological_Process_2021",
        "input_genes": 50,
        "background_genes": 20000,
        "results": [
            {
                "Term": "neuron projection morphogenesis",
                "Overlap": "3/145",  # 3 candidates in 145 genes in this GO term
                "p_value": 1.2e-5,
                "adjusted_p_value": 0.001,
                "z_score": 3.2,
                "combined_score": 45.8,
                "genes": ["SIRT3", "MPV17", "ZNF391"]
            },
            ...
        ]
    }
    
    gseapy Notes:
    - Uses Enrichr for fast lookup (no multiple testing penalty applied)
    - Multiple databases available: GO, KEGG, Reactome, etc.
    - Typically runs in <1 second per gene set
    """
    pass

def run_prerank_gsea(gene_scores: Dict[str, float], gene_set_db: str,
                     output_dir: str) -> Dict:
    """
    Run pre-ranked GSEA using gene importance scores.
    
    Args:
        gene_scores: {"SIRT3": 0.85, "MPV17": 0.78, ...}
                     (e.g., consistency_score or biological_plausibility_score)
        gene_set_db: "GO_Biological_Process_2021"
    
    Returns: GSEA results with NES (Normalized Enrichment Score)
    """
    pass
```

**Function 3: Multi-Database Enrichment**
```python
def run_multi_enrichment(gene_list: List[str], output_dir: str) -> Dict:
    """
    Run enrichment across multiple databases and compare results.
    
    Databases:
    - GO_Biological_Process_2021
    - GO_Cellular_Component_2021
    - GO_Molecular_Function_2021
    - KEGG_2019_Human
    - Reactome_2022
    - Human_Phenotype_Ontology
    
    Returns combined results with convergence analysis.
    """
    pass
```

**Function 4: Visualization**
```python
def plot_go_results(enrichment_results: Dict, output_dir: str) -> None:
    """
    Generate plots:
    1. Barplot of top 20 enriched terms (by adjusted p-value)
    2. Bubble plot (x=gene_count, y=p_value, size=combined_score)
    3. Network plot showing term relationships (if igraph available)
    4. Comparison across databases (heatmap)
    
    Saved to: output_dir/go_plots/
    """
    pass
```

**Function 5: Reporting**
```python
def generate_go_report(enrichment_results: Dict, output_dir: str) -> Dict:
    """
    Create comprehensive GO enrichment summary.
    
    Output: go_enrichment_summary.json
    ```json
    {
        "top_candidates": {
            "input_genes": 50,
            "enriched_bp": [
                {
                    "term": "neuron projection morphogenesis",
                    "genes": ["SIRT3", "MPV17"],
                    "p_value": 0.001
                }
            ],
            "enriched_cc": [...],
            "enriched_mf": [...],
            "kegg_pathways": [...],
            "converged_pathway": "Mitochondrial dysfunction + circadian regulation"
        }
    }
    ```
    """
    pass
```

#### Command-Line Interface
```bash
python go_enrichment.py \
    --candidates experiments/analysis/novel_candidates/novel_candidates_ranked.csv \
    --known-markers experiments/known_markers.json \
    --output-dir experiments/analysis/go_enrichment/ \
    --databases GO_Biological_Process_2021 KEGG_2019_Human Reactome_2022 \
    --rank-cutoff 50 \
    --make-plots \
    --verbose
```

---

## Module 3: Protein-Protein Interaction Networks

### 3.1 Overview
Construct and analyze PPI networks to:
1. Map interactions between novel candidates and known markers
2. Identify hub genes and network communities
3. Discover intermediate proteins linking candidates to plasticity pathways
4. Quantify network topology and biological significance

### 3.2 Implementation: `ppi_network_analysis.py`

#### Data Sources
- **STRING DB**: https://string-db.org (API)
  - Confidence score threshold: 0.4 (medium confidence)
  - Includes physical and functional interactions
  - API free tier: 1 query/second
  
- **BioGRID**: https://thebiogrid.org (Human PPI curated)
  - Physical interactions only
  - High coverage, well-curated
  - API available

#### Dependencies
```python
import networkx as nx
import requests
import json
import pandas as pd
from itertools import combinations
```

#### Core Functions

**Function 1: Query STRING DB**
```python
def query_string_db(gene_list: List[str], species: str = "9606",  # 9606 = Homo sapiens
                    score_threshold: float = 0.4,
                    interaction_type: str = "all") -> Dict:
    """
    Query STRING database for protein-protein interactions.
    
    Args:
        gene_list: List of gene symbols (e.g., top 50 candidates + known markers)
        species: NCBI taxonomy ID
        score_threshold: Minimum confidence (0-1)
        interaction_type: "all", "physical", "functional"
    
    Returns:
    {
        "interactions": [
            {
                "protein1": "SIRT3",
                "protein2": "SIRT1",
                "score": 0.867,
                "nscore": 0.0,      # neighborhood score
                "fscore": 0.567,    # fusion score
                "pscore": 0.0,      # phylogenetic score
                "tscore": 0.3,      # text-mining score
                "dscore": 0.3,      # database score
                "ascore": 0.0       # experimental score
            },
            ...
        ],
        "stringdb_ids": {"SIRT3": "9606.ENSP00000316596", ...}
    }
    
    STRING API endpoint:
    https://string-db.org/api/json/network?identifiers=SIRT3%0AMVP17&species=9606
    
    Interaction scores represent confidence from different sources:
    - nscore: Neighborhood (genomic context)
    - fscore: Gene fusion
    - pscore: Phylogenetic profile
    - tscore: Text mining
    - dscore: Database (curated)
    - ascore: Experimental
    - Combined score: fusion of above
    """
    pass

def query_biogrid(gene_list: List[str], interaction_type: str = "physical") -> Dict:
    """
    Query BioGRID API as alternative/complementary source.
    
    BioGRID REST API:
    https://webservice.thebiogrid.org/
    """
    pass

def filter_interactions(interactions: List[Dict], min_score: float = 0.4,
                        require_evidence: int = 1) -> List[Dict]:
    """
    Filter interactions by confidence threshold and evidence.
    Removes low-confidence noise.
    """
    pass
```

**Function 2: Build Network Graph**
```python
def build_ppi_network(interactions: List[Dict], gene_metadata: Dict = None) -> nx.Graph:
    """
    Construct NetworkX graph from interaction data.
    
    Node attributes:
    - label: Gene symbol
    - type: "novel_candidate" | "known_marker" | "intermediate"
    - rank: Ranking from candidate discovery
    - go_terms: Top GO terms enriched for this gene
    - pubmed_score: Literature evidence score
    
    Edge attributes:
    - weight: Interaction confidence score
    - types: ["physical", "functional", "text_mining", ...]
    
    Returns: nx.Graph object
    """
    pass

def add_indirect_interactions(G: nx.Graph, max_path_length: int = 2) -> nx.Graph:
    """
    Optionally add indirect interactions (paths of length 2-3).
    Identifies intermediate proteins connecting candidates to known markers.
    
    Returns: Augmented graph with edge attribute "is_indirect"
    """
    pass
```

**Function 3: Network Analysis Metrics**
```python
def compute_network_metrics(G: nx.Graph) -> Dict:
    """
    Compute topological metrics for network characterization.
    
    Returns:
    {
        "global_metrics": {
            "num_nodes": 87,
            "num_edges": 234,
            "density": 0.062,
            "diameter": 5,
            "avg_clustering_coefficient": 0.28,
            "avg_shortest_path": 2.8
        },
        "node_metrics": {
            "SIRT3": {
                "degree": 12,
                "betweenness_centrality": 0.048,
                "closeness_centrality": 0.65,
                "eigenvector_centrality": 0.32,
                "clustering_coefficient": 0.35,
                "role": "hub"  # or "bridge" or "peripheral"
            },
            ...
        },
        "community_detection": {
            "num_communities": 4,
            "modularity": 0.42,
            "communities": [
                {"members": ["SIRT3", "SIRT1", ...], "enriched_terms": ["mitochondria", ...]},
                ...
            ]
        }
    }
    """
    pass

def detect_communities(G: nx.Graph, method: str = "louvain") -> Dict:
    """
    Identify network communities (tightly connected subgraphs).
    
    Methods:
    - Louvain: Fast, good modularity
    - Greedy modularity optimization
    - Spectral clustering
    
    For each community, extract:
    - Member genes
    - Shared GO terms (enrichment within community)
    - Biological role hypothesis
    """
    pass

def identify_hubs_and_bridges(G: nx.Graph) -> Dict:
    """
    Identify key network nodes:
    - Hub genes: High degree, high betweenness centrality
    - Bridge genes: Connect otherwise isolated subnetworks
    - Peripheral genes: Low connectivity, potentially novel targets
    
    Categorize as:
    - "hub": degree > 75th percentile
    - "bridge": betweenness > 75th percentile
    - "connector": within both categories
    - "peripheral": degree < 25th percentile
    """
    pass
```

**Function 4: Ranking Network Nodes**
```python
def rank_candidates_by_network(G: nx.Graph, candidate_list: List[str],
                               known_markers: List[str]) -> pd.DataFrame:
    """
    Re-rank novel candidates by network-based importance.
    
    Scoring combines:
    - Degree to known markers (higher = stronger link to known biology)
    - Shortest path to known markers (shorter = closer to established pathways)
    - Network centrality (eigenvector, betweenness)
    - Community enrichment (are community members enriched in GO terms?)
    
    Returns ranked DataFrame:
    Gene | Network_Score | Degree_To_KnownMarkers | Network_Role | Community
    SIRT3 | 0.87 | 5 | hub | mitochondria_cluster
    MPV17 | 0.82 | 4 | hub | mitochondria_cluster
    ...
    """
    pass
```

**Function 5: Visualization**
```python
def visualize_ppi_network(G: nx.Graph, output_file: str, 
                          layout: str = "spring", 
                          highlight_genes: List[str] = None) -> None:
    """
    Generate interactive and static network visualizations.
    
    Outputs:
    1. Interactive HTML (plotly + pyvis):
       - Zoomable, draggable network
       - Node tooltips with metadata
       - Edge tooltips with interaction scores
       - File: network_visualization.html
    
    2. Static PNG (high-res):
       - Circular layout: Communities as rings
       - Force-directed layout: Natural organization
       - Color by: node_type (novel/known/intermediate)
       - Size by: degree
       - File: network_layout_*.png
    
    3. Subnetwork around top candidates:
       - For each top 10 candidate, show ego-network (k=2)
       - File: network_ego_GENE.png
    
    Layout algorithms:
    - spring_layout: Force-directed (default, good aesthetics)
    - circular_layout: Communities as circles
    - kamada_kawai_layout: Energy minimization
    """
    pass

def plot_network_metrics(metrics: Dict, output_dir: str) -> None:
    """
    Generate plots for network metrics:
    1. Degree distribution (log-log)
    2. Centrality comparison (scatter, colored by role)
    3. Community sizes (bar chart)
    4. Clustering coefficient vs degree
    """
    pass
```

**Function 6: Reporting**
```python
def generate_ppi_report(G: nx.Graph, metrics: Dict, rankings: pd.DataFrame,
                       output_dir: str) -> Dict:
    """
    Create comprehensive PPI network analysis report.
    
    Output: network_analysis_report.json
    ```json
    {
        "network_summary": {
            "nodes": 87,
            "edges": 234,
            "density": 0.062,
            "modularity": 0.42,
            "avg_clustering": 0.28
        },
        "top_hubs": [
            {"gene": "SIRT3", "degree": 12, "role": "mitochondrial_hub"},
            ...
        ],
        "communities": [
            {
                "id": 1,
                "size": 20,
                "members": ["SIRT3", "SIRT1", ...],
                "enriched_go_terms": ["mitochondrial respiration", ...],
                "biological_theme": "Mitochondrial stress response"
            },
            ...
        ],
        "candidate_network_scores": [...]
    }
    ```
    """
    pass
```

#### Command-Line Interface
```bash
python ppi_network_analysis.py \
    --candidates experiments/analysis/novel_candidates/novel_candidates_ranked.csv \
    --known-markers experiments/known_markers.json \
    --go-enrichment experiments/analysis/go_enrichment/go_results.json \
    --output-dir experiments/analysis/ppi_networks/ \
    --score-threshold 0.4 \
    --make-plots \
    --max-genes 100 \
    --verbose
```

---

## Module 4: Biological Integration

### 4.1 Overview
Integrate results from all three modules into unified biological hypotheses.

### 4.2 Implementation: `biological_integration.py`

#### Core Functions

```python
def integrate_evidence(pubmed_results: Dict, go_results: Dict, 
                       network_results: Dict,
                       candidate_rankings: pd.DataFrame) -> pd.DataFrame:
    """
    Create unified score combining:
    1. Literature evidence (pubmed_score: relevance + paper count)
    2. Functional enrichment (go_score: convergence of pathways)
    3. Network topology (network_score: centrality + connection to known markers)
    4. Computational ranking (original consistency score)
    
    Final score: weighted average
    final_score = (0.25 * pubmed + 0.25 * go + 0.25 * network + 0.25 * original)
    
    Returns: Integrated ranking DataFrame
    Gene | Final_Score | PubMed_Evidence | GO_Convergence | Network_Role
    SIRT3 | 0.88 | 0.82 | 0.95 | hub
    """
    pass

def generate_biological_hypotheses(integrated_ranking: pd.DataFrame,
                                   network_communities: List[Dict],
                                   go_terms: Dict) -> List[Dict]:
    """
    Generate testable biological hypotheses for top candidates.
    
    Template per candidate:
    ```
    Candidate: SIRT3
    Ranking: 1 (Score: 0.88)
    
    Literature Evidence:
    - 42 relevant PubMed papers (relevance score: 0.82)
    - Associated genes: SIRT1, FOXO3, PRKAA2
    - Emerging themes: NAD+ metabolism, mitochondrial stress, aging
    
    Functional Context (GO):
    - Enriched in: mitochondrial respiration, NAD+ metabolism, stress response
    - Co-localizes with: SIRT1, PRKAA2 (same GO terms)
    
    Network Role:
    - Hub gene (12 direct interactions)
    - Bridge between mitochondria cluster and synaptic cluster
    - 1 degree away from known markers: BDNF, NTRK2, ARC
    
    Hypothesis 1 (Direct):
    SIRT3 coordinates mitochondrial function with SIRT1 during activity-dependent 
    plasticity. Acute activity (elevated BDNF/ARC) triggers SIRT1→FOXO3 signaling,
    which activates SIRT3 for mitochondrial bioenergetics to support synaptic 
    protein synthesis.
    
    Testable Prediction:
    - SIRT3 knockout should impair activity-induced BDNF expression
    - SIRT3 should show burst-like expression during cognitive tasks
    - Co-IP should confirm SIRT1-SIRT3 interaction in brain
    
    Hypothesis 2 (Network):
    SIRT3 acts as a "sensor" linking synaptic activity to metabolic adaptation.
    The SIRT3-connected network (mitochondria → NAD+ metabolism → circadian rhythm)
    may coordinate plastic changes across timescales (minutes to circadian).
    
    Confidence: HIGH (consistent evidence across modules, >50 papers, hub status)
    ```
    """
    pass

def create_master_report(integrated_ranking: pd.DataFrame, 
                        hypotheses: List[Dict],
                        output_file: str) -> None:
    """
    Generate final comprehensive report markdown.
    
    Sections:
    1. Executive summary (top 5 candidates)
    2. Tier-2 methodology summary
    3. Integrated ranking table (all candidates with scores)
    4. Biological hypotheses (top 15 candidates)
    5. Network communities and pathways
    6. Recommendations for wet-lab validation
    7. Appendices (detailed GO terms, PPI networks, literature)
    """
    pass
```

---

## Integration Strategy

### Data Flow
```
Input:
  ├─ novel_candidates_ranked.csv (from Tier 1)
  ├─ known_markers.json
  └─ go_enrichment results (optional, from Tier 2 preprocessing)

Module 1: PubMed Search
  ├─ Query: (gene_name) AND (neuroplasticity OR brain OR development)
  ├─ Cache results locally
  ├─ Score relevance
  └─ Output: candidate_literature_evidence.json

Module 2: GO Enrichment
  ├─ Prepare gene sets: top_candidates, high_confidence, clusters
  ├─ Query: GO_BP, GO_CC, GO_MF, KEGG, Reactome
  ├─ Identify convergent pathways
  └─ Output: go_enrichment_summary.json, plots/

Module 3: PPI Networks
  ├─ Query STRING DB for interactions
  ├─ Build network graph
  ├─ Compute centrality metrics
  ├─ Detect communities
  ├─ Identify hubs and bridges
  └─ Output: network_graph.graphml, network_metrics.json, visualizations/

Module 4: Integration
  ├─ Combine scores: pubmed + go + network + original ranking
  ├─ Generate unified hypotheses
  └─ Output: comprehensive_biology_report.md, master_ranking.csv
```

### Inter-Module Dependencies
- **PubMed → Integration**: Provides evidence weight
- **GO Enrichment → Integration**: Validates functional coherence
- **PPI Network → Integration**: Discovers mechanistic connections
- **All → Integration**: Consensus scoring and hypothesis generation

---

## Data Flow Diagram

```
┌─────────────────────────────┐
│ Tier 1 Computational Results │
│ (Novel Candidates Ranked)    │
└──────────────┬──────────────┘
               │
        ┌──────┴──────┬──────────┬─────────────┐
        ▼             ▼          ▼             ▼
  ┌──────────┐  ┌──────────┐ ┌──────────┐ ┌──────────┐
  │ PubMed   │  │GO Term   │ │ PPI      │ │Known     │
  │ Search   │  │Enrichment│ │ Networks │ │Markers   │
  └────┬─────┘  └────┬─────┘ └────┬─────┘ └────┬─────┘
       │             │            │            │
       ▼             ▼            ▼            ▼
   Literature   Functional   Network      Validation
   Evidence     Coherence    Topology     Reference
       │             │            │            │
       └─────────────┴────────────┴────────────┘
              │
              ▼
       ┌────────────────┐
       │ Biological     │
       │ Integration    │
       │ & Scoring      │
       └────────┬───────┘
                │
                ▼
       ┌─────────────────────┐
       │ Master Ranking      │
       │ & Hypotheses        │
       │ (Top 15 candidates) │
       └─────────────────────┘
                │
        ┌───────┴────────┬─────────────┐
        ▼                ▼             ▼
   Comprehensive    Network       Biological
   Report           Visualizations Hypotheses
```

---

## Implementation Timeline

### Week 1: Setup & Module 1 (PubMed)
- **Days 1-2**: Environment setup, dependency verification
  - Test Entrez API access
  - Set up caching infrastructure
  - Validate gene lists (known markers, top candidates)

- **Days 3-4**: `pubmed_search.py` implementation
  - Core search functions
  - Relevance scoring
  - Batch processing with caching

- **Day 5**: Testing & caching optimization
  - Test with 10 genes
  - Full run on known markers (validation)
  - Full run on top 50 candidates

### Week 2: Modules 2 & 3 (GO & PPI)
- **Days 1-2**: `go_enrichment.py` implementation
  - Multi-database enrichment
  - Convergence analysis
  - Visualization

- **Days 3-4**: `ppi_network_analysis.py` implementation
  - STRING DB queries
  - Graph construction
  - Network metrics & community detection
  - Visualization (HTML + static)

- **Day 5**: Testing both modules
  - Full pipeline run
  - Performance profiling
  - Edge case handling

### Week 3: Integration & Finalization
- **Days 1-2**: `biological_integration.py`
  - Unified scoring
  - Hypothesis generation
  - Master report generation

- **Days 3-4**: `tier2_runner.py` orchestration
  - Command-line interface
  - Error handling & logging
  - Documentation

- **Day 5**: Final validation & reporting
  - End-to-end pipeline test
  - Result verification
  - Generate comprehensive report

---

## Expected Outputs

### Final Deliverables

**1. experiments/analysis/tier2_integrated_report/**
```
├── comprehensive_biology_report.md      [Primary deliverable]
├── master_ranking_integrated.csv        [Top candidates with all scores]
├── top_15_hypotheses.json               [Testable predictions]
└── integration_summary.json             [Score composition analysis]
```

**2. experiments/analysis/pubmed_results/**
```
├── candidate_literature_evidence.json
├── known_marker_papers.json
├── pubmed_metadata.json
└── pubmed_cache.json                    [Persistent cache for reuse]
```

**3. experiments/analysis/go_enrichment/**
```
├── go_enrichment_summary.json
├── go_results_bp.csv                    [Biological process terms]
├── go_results_cc.csv                    [Cellular component]
├── go_results_mf.csv                    [Molecular function]
├── kegg_pathways.csv
├── reactome_pathways.csv
└── go_plots/
    ├── go_barplot_top20.png
    ├── go_bubble_plot.png
    ├── pathway_comparison_heatmap.png
    └── term_network.html                [Interactive term relationships]
```

**4. experiments/analysis/ppi_networks/**
```
├── network_graph.graphml                [Full graph for further analysis]
├── network_metrics.json
├── network_ranking.csv                  [Candidates ranked by network metrics]
├── communities_analysis.json
├── network_visualization.html           [Interactive pyvis visualization]
├── network_plots/
│   ├── network_circular_layout.png
│   ├── network_spring_layout.png
│   ├── degree_distribution.png
│   ├── centrality_scatter.png
│   └── network_ego_*.png                [Ego-networks for top candidates]
└── network_communities.json             [Community composition & GO enrichment]
```

### Report Structure Example

```markdown
# Tier 2 Comprehensive Biology Analysis Report

## Executive Summary
- **Top 5 Candidates** with integrated scores
- **Key Discoveries**: Novel pathways linked to known plasticity markers
- **Recommendations**: Prioritization for wet-lab validation

## Methodology
- PubMed search strategy & filtering
- GO enrichment protocol & databases
- PPI network construction & analysis

## Integrated Ranking
[Table: Gene | Score | PubMed | GO | Network | Original]

## Biological Hypotheses (Top 15)
### Rank 1: SIRT3 (Score: 0.88)
**Literature Evidence**: 42 relevant papers, strong aging/mitochondria connection
**Functional Role**: Hub in mitochondrial respiration pathway
**Network Position**: Bridge between mitochondrial and synaptic clusters
**Hypothesis**: SIRT3 coordinates mitochondrial-synaptic plasticity...
**Testable Predictions**: [3-5 specific experiments]

[... 14 more candidates ...]

## Network Communities & Pathways
- Community 1 (n=20): Mitochondrial cluster (SIRT3, FOXO3, ...)
- Community 2 (n=18): Synaptic cluster (BDNF, ARC, SYN1, ...)
- ...

## Wet-Lab Validation Roadmap
- Priority Tier 1: SIRT3, MPV17 (highest confidence)
- Priority Tier 2: [5-7 candidates]
- Priority Tier 3: [remaining top 15]

## Appendices
- Full GO term tables
- Network statistics
- Literature summaries
```

---

## Dependencies & Resources

### Required Python Packages
```toml
[dependencies]
entrez-bio = ">=1.0"          # BioPython Entrez (typically pre-installed)
gseapy = "==1.1.10"           # GO enrichment (already in environment)
networkx = ">=2.6"            # Graph analysis
requests = "==2.32.5"         # HTTP requests (STRING DB)
pandas = "==2.3.3"            # Data manipulation
matplotlib = ">=3.5"          # Static plots
plotly = ">=5.0"              # Interactive plots
pyvis = ">=0.3"               # Network visualization
scipy = "==1.16.2"            # Scientific computing

# Optional for advanced analysis
igraph = ">=0.10"             # Fast community detection
seaborn = ">=0.12"            # Statistical visualization
```

### External APIs & Resources
1. **NCBI Entrez** (PubMed)
   - Endpoint: https://eutils.ncbi.nlm.nih.gov/
   - Rate: 3 req/sec (without API key), 10 req/sec (with key)
   - Cost: Free (register for API key)

2. **STRING Database**
   - Endpoint: https://string-db.org/api/json/
   - Rate: 1 req/sec
   - Cost: Free
   - Coverage: ~20,000 human proteins

3. **Enrichr (GO Terms)**
   - Endpoint: https://maayanlab.cloud/Enrichr/enrich
   - Rate: Fast (<1 sec/query)
   - Cost: Free
   - Databases: GO, KEGG, Reactome, etc.

### Development Resources
- **STRING API Documentation**: https://string-db.org/cgi/help?subpage=api
- **NCBI Entrez Utilities**: https://www.ncbi.nlm.nih.gov/books/NBK3734/
- **gseapy Documentation**: https://gseapy.readthedocs.io/
- **NetworkX Documentation**: https://networkx.org/

---

## Success Criteria

### Module-Level Success
✅ **PubMed Search**
- All top 50 candidates queried successfully
- ≥100 papers retrieved per known marker (validation)
- Relevance scoring consistent across genes
- Caching working to prevent redundant API calls

✅ **GO Enrichment**
- ≥5 significant terms per candidate (p < 0.05)
- Convergence across databases (consensus pathways identified)
- GO visualization clear and interpretable
- Comparison with known markers validates enrichment method

✅ **PPI Networks**
- Network contains all input genes + intermediates (87 nodes expected)
- Hub genes (SIRT3, BDNF, ARC) identified with high centrality
- ≥3 communities detected with distinct biological themes
- Network visualizations interactive and publication-ready

✅ **Biological Integration**
- Integrated score shows positive correlation with original ranking
- Top 15 candidates have consensus support across modules (score >0.75)
- Hypotheses testable within 2-3 months of wet-lab experiments
- Master report clear and actionable for biologists

### Overall Project Success
- **Discovery**: ≥10 novel candidates with high-confidence biological support
- **Validation**: Known markers show expected enrichment patterns
- **Integration**: All three modules contribute meaningfully to final ranking
- **Reproducibility**: Full pipeline runs in <24 hours on standard hardware
- **Documentation**: Step-by-step guide enables reproduction by others

---

## Notes & Considerations

### Performance Optimization
- PubMed queries: Cache heavily to minimize API calls (typical: 200 unique genes → 200 API calls)
- STRING queries: Batch where possible (up to 100 genes per request)
- GO enrichment: Run all databases in single gseapy call for efficiency
- Network analysis: Use graph algorithms optimized for sparse graphs

### Error Handling
- **API downtime**: Implement retry logic with exponential backoff
- **Invalid gene names**: Validate against HGNC database; offer alternatives
- **Missing interactions**: Gracefully handle genes with no PPI data (peripheral nodes)
- **Low evidence genes**: Flag candidates with <3 papers; consider removing from analysis

### Data Quality
- Ensure gene symbols are current (HGNC approved symbols only)
- Exclude genes with <5 PubMed papers (likely false positives)
- Validate network metrics (disconnected components, etc.)
- Cross-check GO terms against multiple databases

### Biological Interpretation
- Network hubs ≠ causally important (may be "promiscuous" proteins)
- GO enrichment is hypothesis-generating, not hypothesis-testing
- Literature frequency biased by publication history (older genes more papers)
- Recommend wet-lab validation before strong claims

---

## Next Steps

1. **Immediate** (Week 1):
   - Set up Entrez API access with email/key
   - Prepare gene lists and known markers JSON
   - Initialize caching infrastructure

2. **Development** (Weeks 1-3):
   - Implement modules in order: PubMed → GO → PPI → Integration
   - Test each module independently
   - Validate with known genes (BDNF, ARC, etc.)

3. **Finalization** (Week 3):
   - Generate comprehensive report
   - Review results with domain experts
   - Prepare recommendations for wet-lab validation

4. **Follow-up** (Post-Tier 2):
   - Experimental validation of top candidates
   - Refine computational model based on wet-lab results
   - Iterate on hypothesis generation

---

**Document Version**: 1.0  
**Last Updated**: 2025-04-19  
**Status**: Implementation-Ready  
**Author**: Computational Biology Analysis Team