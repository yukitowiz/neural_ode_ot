#!/usr/bin/env python3
"""
Tier 2-3: Protein-Protein Interaction Network Analyzer
======================================================

Builds and analyzes PPI networks using STRING database to identify network
topology, hub genes, and mechanistic connections between novel and known markers.

Features:
- STRING database API queries for PPI data
- NetworkX graph construction and analysis
- Community detection using modularity optimization
- Centrality-based gene ranking (degree, betweenness, eigenvector)
- Interactive HTML and static visualizations
- Comprehensive JSON + CSV reporting

Usage:
    python ppi_network_analyzer.py \
        --candidates experiments/analysis/novel_candidates_ranked.csv \
        --output-dir experiments/analysis/ppi_networks/ \
        --top-n 50 \
        --make-plots \
        --verbose

Author: Neural ODE-OT Tier 2 Team
"""

import json
import logging
import time
import requests
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple, Any
# dataclasses may not be available in some constrained Python environments.
# Provide a robust fallback similar to pubmed_literature_validator.py so the
# script can still run even if the dataclasses module/backport is missing.
try:
    # Prefer built-in dataclasses (Python 3.7+)
    from dataclasses import dataclass, asdict  # type: ignore
except Exception:  # NO-SILENT-FALLBACK-EXEMPT: deferred stdlib/backport dataclasses import fallback
    try:
        # Try the dataclasses backport (if installed)
        import dataclasses as _dataclasses_backport  # type: ignore
        dataclass = _dataclasses_backport.dataclass
        asdict = _dataclasses_backport.asdict
    except Exception:  # NO-SILENT-FALLBACK-EXEMPT: deferred minimal dataclass fallback when backport unavailable
        # Minimal fallback implementations to keep code runnable.
        def dataclass(cls=None, **kwargs):
            if cls is None:
                return lambda cls: cls
            return cls
        def asdict(obj):
            if hasattr(obj, "__dict__"):
                return dict(obj.__dict__)
            return {}
from collections import defaultdict
import csv

try:
    import networkx as nx
    import pandas as pd
    import numpy as np
except ImportError as e:
    print(f"ERROR: Missing required package: {e}")
    print("Install with: pip install networkx pandas numpy")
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
    logger.warning("Matplotlib/Seaborn not available - static plots disabled")

try:
    from pyvis.network import Network
    PYVIS_AVAILABLE = True
except ImportError:
    PYVIS_AVAILABLE = False
    logger.warning("pyvis not available - interactive HTML visualization disabled")


# ============================================================================
# CONFIGURATION
# ============================================================================

# STRING API Configuration
STRING_API_URL = "https://string-db.org/api/json/network"
STRING_SPECIES_ID = 9606  # Homo sapiens
STRING_SCORE_THRESHOLD = 0.4  # 0-1 scale
STRING_MAX_GENES_PER_REQUEST = 100
STRING_TIMEOUT = 30  # seconds
STRING_MAX_RETRIES = 3

# Network analysis parameters
MIN_NETWORK_SIZE = 10  # Minimum nodes for analysis
COMMUNITY_DETECTION_METHOD = "louvain"  # or "greedy" for modularity
CENTRALITY_METHODS = ["degree", "betweenness", "eigenvector"]

# Known plasticity markers for validation
KNOWN_PLASTICITY_MARKERS = [
    "BDNF", "NTRK2", "ARC", "EGR1", "FOS", "JUN", "NPAS4",
    "CAMK2A", "CAMK2B", "SYN1", "SYN2", "SYP", "DLG4", "HOMER1",
    "SHANK3", "GRIN1", "GRIA1", "GRIA2", "CREB1", "ATF3", "GAP43"
]


@dataclass
class NetworkMetrics:
    """Data class for network topological metrics."""
    num_nodes: int
    num_edges: int
    density: float
    diameter: Optional[int]
    avg_clustering_coefficient: float
    avg_shortest_path: Optional[float]
    num_components: int
    modularity: Optional[float]

    def to_dict(self) -> Dict:
        return asdict(self)


@dataclass
class NodeMetrics:
    """Data class for per-node centrality metrics."""
    gene: str
    degree: int
    degree_centrality: float
    betweenness_centrality: float
    eigenvector_centrality: float
    clustering_coefficient: float
    community: Optional[int] = None
    role: str = "peripheral"  # hub, bridge, connector, peripheral

    def to_dict(self) -> Dict:
        return asdict(self)


# ============================================================================
# STRING DATABASE FUNCTIONS
# ============================================================================

def query_string_db(gene_list: List[str],
                   score_threshold: float = STRING_SCORE_THRESHOLD,
                   max_retries: int = STRING_MAX_RETRIES) -> Dict:
    """
    Query STRING database for protein-protein interactions.

    Args:
        gene_list: List of gene symbols (HGNC approved symbols)
        score_threshold: Minimum confidence score (0-1)
        max_retries: Number of retry attempts on failure

    Returns:
        Dictionary with interactions data or error information
    """
    # Format identifiers: space-separated or newline-separated
    identifiers = "%0d".join(gene_list)

    params = {
        "identifiers": identifiers,
        "species": STRING_SPECIES_ID,
        "required_score": int(score_threshold * 1000),  # STRING uses 0-1000 scale
        "add_nodes": "0",  # Only return requested genes
        "caller_identity": "NeuralODE_OT_Tier2"
    }

    logger.info(f"Querying STRING DB for {len(gene_list)} genes (threshold={score_threshold})")

    for attempt in range(max_retries):
        try:
            response = requests.post(
                STRING_API_URL,
                data=params,
                timeout=STRING_TIMEOUT
            )
            response.raise_for_status()

            data = response.json()
            logger.info(f"✓ Retrieved {len(data)} interactions")

            return {
                "interactions": data,
                "status": "success",
                "genes_queried": len(gene_list)
            }

        except Exception as e:
            if attempt < max_retries - 1:
                wait_time = 2 ** attempt
                logger.warning(f"Attempt {attempt+1} failed, retrying in {wait_time}s: {e}")
                time.sleep(wait_time)
            else:
                logger.error(f"All {max_retries} attempts failed: {e}")
                return {
                    "status": "error",
                    "message": str(e),
                    "genes_queried": len(gene_list)
                }

    return None


# ============================================================================
# NETWORK CONSTRUCTION
# ============================================================================

def build_ppi_network(interactions: List[Dict],
                     gene_metadata: Optional[Dict] = None) -> nx.Graph:
    """
    Build NetworkX undirected graph from STRING interactions.

    Args:
        interactions: List of interaction dictionaries from STRING
        gene_metadata: Optional metadata (categories, scores) per gene

    Returns:
        NetworkX Graph object
    """
    G = nx.Graph()

    logger.info("Building network graph...")
    # Log a small sample of interactions for debugging (safe-guarded)
    if interactions:
        try:
            logger.debug("Sample STRING interactions (first 5): %s", interactions[:5])
        except Exception:  # NO-SILENT-FALLBACK-EXEMPT: benign debug-preview formatting guard for non-serializable interaction objects
            # In rare cases interactions may contain non-serializable objects
            pass

    if not interactions:
        logger.warning("No interactions provided, creating empty graph")
        return G

    for interaction in interactions:
        try:
            # Tolerate multiple possible key names returned by STRING or other PPI sources.
            # Try a set of candidate keys for protein A and B, falling back to empty string.
            protein_a = (
                interaction.get("preferredName_a")
                or interaction.get("preferred_name_a")
                or interaction.get("preferredNameA")
                or interaction.get("queryItemA")
                or interaction.get("query_item_a")
                or interaction.get("stringId_A")
                or interaction.get("protein1")
                or interaction.get("node1")
                or ""
            )
            protein_b = (
                interaction.get("preferredName_b")
                or interaction.get("preferred_name_b")
                or interaction.get("preferredNameB")
                or interaction.get("queryItemB")
                or interaction.get("query_item_b")
                or interaction.get("stringId_B")
                or interaction.get("protein2")
                or interaction.get("node2")
                or ""
            )
            # Score field can be under different names as well
            score_val = (
                interaction.get("score")
                or interaction.get("combined_score")
                or interaction.get("combinedScore")
                or interaction.get("confidence")
                or interaction.get("weight")
                or 0
            )
            try:
                score = float(score_val)
            except Exception as exc:
                logger.warning("Invalid STRING interaction score %r (%s); defaulting to 0.0", score_val, exc)
                score = 0.0

            if not (protein_a and protein_b):
                continue

            # Add nodes with metadata
            G.add_node(protein_a)
            G.add_node(protein_b)

            if gene_metadata:
                if protein_a in gene_metadata:
                    G.nodes[protein_a].update(gene_metadata[protein_a])
                if protein_b in gene_metadata:
                    G.nodes[protein_b].update(gene_metadata[protein_b])

            # Add edge with confidence score as weight
            G.add_edge(protein_a, protein_b, weight=score)

        except Exception as e:
            logger.warning(f"Error processing interaction: {e}")
            continue

    logger.info(f"✓ Built network: {len(G.nodes())} nodes, {len(G.edges())} edges")

    return G


def add_node_attributes(G: nx.Graph,
                       candidates: Optional[List[str]] = None,
                       known_markers: Optional[List[str]] = None) -> nx.Graph:
    """
    Add attributes to graph nodes (type, rank, category).

    Args:
        G: NetworkX graph
        candidates: List of novel candidate genes
        known_markers: List of known marker genes

    Returns:
        Modified graph with attributes
    """
    for node in G.nodes():
        node_upper = node.upper()

        # Determine node type
        if known_markers and node_upper in known_markers:
            G.nodes[node]["node_type"] = "known_marker"
        elif candidates and node_upper in candidates:
            G.nodes[node]["node_type"] = "novel_candidate"
        else:
            G.nodes[node]["node_type"] = "intermediate"

        # Mark known plasticity genes
        if node_upper in KNOWN_PLASTICITY_MARKERS:
            G.nodes[node]["is_plasticity_marker"] = True
        else:
            G.nodes[node]["is_plasticity_marker"] = False

    logger.info("Added node attributes")
    return G


# ============================================================================
# NETWORK METRICS COMPUTATION
# ============================================================================

def compute_network_metrics(G: nx.Graph) -> NetworkMetrics:
    """
    Compute global topological metrics for the network.

    Args:
        G: NetworkX graph

    Returns:
        NetworkMetrics object with computed metrics
    """
    logger.info("Computing network metrics...")

    num_nodes = len(G.nodes())
    num_edges = len(G.edges())

    if num_nodes < 2:
        logger.warning("Network too small for meaningful metrics")
        return NetworkMetrics(
            num_nodes=num_nodes,
            num_edges=num_edges,
            density=0.0,
            diameter=None,
            avg_clustering_coefficient=0.0,
            avg_shortest_path=None,
            num_components=num_nodes,
            modularity=None
        )

    # Basic metrics
    density = nx.density(G)
    avg_clustering = nx.average_clustering(G)
    num_components = nx.number_connected_components(G)

    # Diameter and average shortest path (only for connected graphs)
    diameter = None
    avg_shortest_path = None

    try:
        if nx.is_connected(G):
            diameter = nx.diameter(G)
            avg_shortest_path = nx.average_shortest_path_length(G)
        else:
            # Use largest connected component
            largest_cc = max(nx.connected_components(G), key=len)
            G_sub = G.subgraph(largest_cc)
            if len(G_sub) > 1:
                diameter = nx.diameter(G_sub)
                avg_shortest_path = nx.average_shortest_path_length(G_sub)
    except Exception as e:
        logger.warning(f"Could not compute diameter/path: {e}")

    # Modularity (requires community detection)
    modularity = None
    try:
        communities = detect_communities_fast(G)
        if communities:
            modularity = nx.algorithms.community.modularity(G, communities)
    except Exception as e:
        logger.warning(f"Could not compute modularity: {e}")

    metrics = NetworkMetrics(
        num_nodes=num_nodes,
        num_edges=num_edges,
        density=density,
        diameter=diameter,
        avg_clustering_coefficient=avg_clustering,
        avg_shortest_path=avg_shortest_path,
        num_components=num_components,
        modularity=modularity
    )

    logger.info(f"  Nodes: {num_nodes}")
    logger.info(f"  Edges: {num_edges}")
    logger.info(f"  Density: {density:.3f}")
    logger.info(f"  Avg clustering: {avg_clustering:.3f}")

    return metrics


def compute_centrality_scores(G: nx.Graph) -> Dict[str, NodeMetrics]:
    """
    Compute centrality measures for all nodes.

    Args:
        G: NetworkX graph

    Returns:
        Dictionary mapping gene -> NodeMetrics object
    """
    logger.info("Computing centrality measures...")

    if len(G.nodes()) == 0:
        return {}

    # Compute centrality measures
    degree_cent = dict(nx.degree_centrality(G))
    betweenness_cent = dict(nx.betweenness_centrality(G))
    clustering_coeff = dict(nx.clustering(G))

    # Eigenvector centrality with fallback
    try:
        eigenvector_cent = dict(nx.eigenvector_centrality(G, max_iter=1000))
    except Exception as exc:
        logger.warning("Eigenvector centrality failed (%s); using 0.0 fallback", exc)
        eigenvector_cent = {node: 0.0 for node in G.nodes()}

    # Degree
    degree_dict = dict(G.degree())

    # Compile metrics
    centrality_scores = {}

    for gene in G.nodes():
        metrics = NodeMetrics(
            gene=gene,
            degree=degree_dict[gene],
            degree_centrality=degree_cent[gene],
            betweenness_centrality=betweenness_cent[gene],
            eigenvector_centrality=eigenvector_cent[gene],
            clustering_coefficient=clustering_coeff[gene]
        )
        centrality_scores[gene] = metrics

    logger.info(f"✓ Computed metrics for {len(centrality_scores)} nodes")

    return centrality_scores


# ============================================================================
# COMMUNITY DETECTION
# ============================================================================

def detect_communities_fast(G: nx.Graph) -> List[Set]:
    """
    Fast community detection using greedy modularity optimization.

    Args:
        G: NetworkX graph

    Returns:
        List of communities (each as a set of nodes)
    """
    try:
        from networkx.algorithms import community
        communities = list(community.greedy_modularity_communities(G))
        logger.info(f"Detected {len(communities)} communities (greedy modularity)")
        return communities
    except Exception as e:
        logger.debug(f"Greedy modularity failed: {e}, using connected components")
        communities = [set(c) for c in nx.connected_components(G)]
        logger.info(f"Detected {len(communities)} connected components")
        return communities


def analyze_communities(G: nx.Graph,
                       communities: List[Set]) -> Dict[int, Dict]:
    """
    Analyze community properties and enrichment.

    Args:
        G: NetworkX graph
        communities: List of communities (sets of nodes)

    Returns:
        Dictionary mapping community_id -> properties
    """
    community_analysis = {}

    for i, community in enumerate(communities):
        genes = list(community)
        subgraph = G.subgraph(genes)

        # Community properties
        internal_edges = subgraph.number_of_edges()
        internal_density = nx.density(subgraph)

        # Count node types in community
        node_types = defaultdict(int)
        for gene in genes:
            node_type = G.nodes[gene].get("node_type", "intermediate")
            node_types[node_type] += 1

        community_analysis[i] = {
            "members": genes,
            "size": len(genes),
            "internal_edges": internal_edges,
            "internal_density": internal_density,
            "node_type_distribution": dict(node_types)
        }

    return community_analysis


# ============================================================================
# RANKING BY NETWORK
# ============================================================================

def rank_genes_by_centrality(centrality_scores: Dict[str, NodeMetrics],
                            candidates: Optional[List[str]] = None) -> pd.DataFrame:
    """
    Rank genes by network centrality metrics.

    Args:
        centrality_scores: Dictionary of NodeMetrics
        candidates: Optional list of candidate genes to filter

    Returns:
        Ranked DataFrame
    """
    rows = []

    for gene, metrics in centrality_scores.items():
        if candidates is None or gene.upper() in candidates:
            rows.append(metrics.to_dict())

    df = pd.DataFrame(rows)

    # Compute composite rank
    if len(df) > 0:
        # Normalize scores to 0-1
        for col in ["degree_centrality", "betweenness_centrality", "eigenvector_centrality"]:
            max_val = df[col].max()
            if max_val > 0:
                df[f"{col}_norm"] = df[col] / max_val
            else:
                df[f"{col}_norm"] = 0

        # Weighted combination
        df["composite_centrality"] = (
            0.3 * df["degree_centrality_norm"] +
            0.5 * df["betweenness_centrality_norm"] +
            0.2 * df["eigenvector_centrality_norm"]
        )

        df = df.sort_values("composite_centrality", ascending=False)

    logger.info(f"Ranked {len(df)} genes by centrality")

    return df


def identify_hub_genes(centrality_scores: Dict[str, NodeMetrics],
                      degree_percentile: float = 0.75,
                      betweenness_percentile: float = 0.75) -> Dict[str, str]:
    """
    Identify hub genes and network bridges.

    Args:
        centrality_scores: Dictionary of NodeMetrics
        degree_percentile: Percentile threshold for degree
        betweenness_percentile: Percentile threshold for betweenness

    Returns:
        Dictionary mapping gene -> role (hub/bridge/connector/peripheral)
    """
    if not centrality_scores:
        return {}

    # Extract metrics
    degrees = [m.degree_centrality for m in centrality_scores.values()]
    betweenness = [m.betweenness_centrality for m in centrality_scores.values()]

    degree_threshold = np.percentile(degrees, degree_percentile * 100)
    betweenness_threshold = np.percentile(betweenness, betweenness_percentile * 100)

    roles = {}

    for gene, metrics in centrality_scores.items():
        is_hub = metrics.degree_centrality >= degree_threshold
        is_bridge = metrics.betweenness_centrality >= betweenness_threshold

        if is_hub and is_bridge:
            role = "connector"
        elif is_hub:
            role = "hub"
        elif is_bridge:
            role = "bridge"
        else:
            role = "peripheral"

        roles[gene] = role

    # Log distribution
    role_counts = defaultdict(int)
    for role in roles.values():
        role_counts[role] += 1

    logger.info(f"Network roles: {dict(role_counts)}")

    return roles


# ============================================================================
# VISUALIZATION
# ============================================================================

def export_network_graphml(G: nx.Graph, output_file: str) -> None:
    """
    Export network as GraphML for visualization in Cytoscape/Gephi.

    Args:
        G: NetworkX graph
        output_file: Path to save GraphML file
    """
    output_path = Path(output_file)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    try:
        nx.write_graphml(G, output_file)
        logger.info(f"✓ Exported GraphML: {output_file}")
    except Exception as e:
        logger.error(f"Error exporting GraphML: {e}")


def visualize_network_html(G: nx.Graph,
                          centrality_scores: Dict[str, NodeMetrics],
                          roles: Dict[str, str],
                          output_file: str) -> None:
    """
    Create interactive HTML visualization using pyvis.

    Args:
        G: NetworkX graph
        centrality_scores: Node centrality metrics
        roles: Node roles (hub/bridge/etc)
        output_file: Path to save HTML
    """
    if not PYVIS_AVAILABLE:
        logger.warning("pyvis not available - skipping interactive visualization")
        return

    logger.info("Creating interactive HTML visualization...")

    output_path = Path(output_file)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    try:
        net = Network(directed=False, height="750px", width="100%")

        # Add nodes with styling based on role
        role_colors = {
            "hub": "#FF6B6B",
            "bridge": "#4ECDC4",
            "connector": "#FFE66D",
            "peripheral": "#95E1D3"
        }

        for node in G.nodes():
            role = roles.get(node, "peripheral")
            metrics = centrality_scores.get(node)

            if metrics:
                size = 10 + metrics.degree * 3
                title = f"{node}\nDegree: {metrics.degree}\nBetweenness: {metrics.betweenness_centrality:.3f}"
            else:
                size = 10
                title = node

            color = role_colors.get(role, "#95E1D3")
            net.add_node(node, title=title, size=size, color=color)

        # Add edges
        for edge in G.edges():
            net.add_edge(*edge)

        # Configure physics
        net.show(output_file)
        logger.info(f"✓ Saved interactive visualization: {output_file}")

    except Exception as e:
        logger.error(f"Error creating HTML visualization: {e}")


def plot_network_layout(G: nx.Graph,
                       centrality_scores: Dict[str, NodeMetrics],
                       output_file: str,
                       layout_algorithm: str = "spring") -> None:
    """
    Create static network visualization with force-directed layout.

    Args:
        G: NetworkX graph
        centrality_scores: Node centrality metrics
        output_file: Path to save PNG
        layout_algorithm: Layout method (spring, circular, kamada_kawai)
    """
    if not PLOTTING_AVAILABLE:
        logger.warning("Matplotlib not available - skipping static visualization")
        return

    logger.info(f"Creating network visualization ({layout_algorithm} layout)...")

    output_path = Path(output_file)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    try:
        fig, ax = plt.subplots(figsize=(14, 10))

        # Generate layout
        if layout_algorithm == "spring":
            pos = nx.spring_layout(G, k=2, iterations=50)
        elif layout_algorithm == "circular":
            pos = nx.circular_layout(G)
        elif layout_algorithm == "kamada_kawai":
            pos = nx.kamada_kawai_layout(G)
        else:
            pos = nx.spring_layout(G, k=2, iterations=50)

        # Node sizes based on degree
        node_sizes = []
        for node in G.nodes():
            metrics = centrality_scores.get(node)
            if metrics:
                size = 100 + metrics.degree * 30
            else:
                size = 100
            node_sizes.append(size)

        # Draw network
        nx.draw_networkx_nodes(G, pos, node_size=node_sizes,
                             node_color="#87CEEB", ax=ax, alpha=0.7)
        nx.draw_networkx_edges(G, pos, alpha=0.2, ax=ax)
        nx.draw_networkx_labels(G, pos, font_size=8, ax=ax)

        ax.set_title("PPI Network")
        ax.axis("off")

        plt.tight_layout()
        plt.savefig(output_file, dpi=300, bbox_inches="tight")
        plt.close()

        logger.info(f"✓ Saved network visualization: {output_file}")

    except Exception as e:
        logger.error(f"Error creating visualization: {e}")


# ============================================================================
# REPORTING
# ============================================================================

def generate_network_report(G: nx.Graph,
                           metrics: NetworkMetrics,
                           centrality_scores: Dict[str, NodeMetrics],
                           communities: Dict[int, Dict],
                           roles: Dict[str, str],
                           output_dir: str) -> None:
    """
    Generate comprehensive network analysis reports.

    Args:
        G: NetworkX graph
        metrics: Global network metrics
        centrality_scores: Per-node metrics
        communities: Community analysis
        roles: Node roles
        output_dir: Output directory
    """
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    # Export GraphML
    export_network_graphml(G, str(output_path / "network_graph.graphml"))

    # Save metrics JSON
    metrics_file = output_path / "network_metrics.json"
    with open(metrics_file, "w") as f:
        json.dump(metrics.to_dict(), f, indent=2)
    logger.info(f"✓ Saved metrics: {metrics_file}")

    # Save centrality scores CSV
    rows = []
    for gene, metrics_obj in centrality_scores.items():
        row = metrics_obj.to_dict()
        row["network_role"] = roles.get(gene, "peripheral")
        rows.append(row)

    df_centrality = pd.DataFrame(rows)
    df_centrality = df_centrality.sort_values("betweenness_centrality", ascending=False)

    centrality_file = output_path / "network_centrality_ranking.csv"
    df_centrality.to_csv(centrality_file, index=False)
    logger.info(f"✓ Saved centrality ranking: {centrality_file}")

    # Save communities JSON
    communities_file = output_path / "network_communities.json"
    with open(communities_file, "w") as f:
        json.dump(communities, f, indent=2, default=str)
    logger.info(f"✓ Saved communities: {communities_file}")

    # Save text summary
    summary_file = output_path / "network_summary.txt"
    with open(summary_file, "w") as f:
        f.write("=" * 80 + "\n")
        f.write("PPI NETWORK ANALYSIS SUMMARY\n")
        f.write("=" * 80 + "\n\n")

        f.write("NETWORK STATISTICS\n")
        f.write("-" * 80 + "\n")
        f.write(f"Nodes: {metrics.num_nodes}\n")
        f.write(f"Edges: {metrics.num_edges}\n")
        f.write(f"Density: {metrics.density:.3f}\n")
        f.write(f"Diameter: {metrics.diameter}\n")
        f.write(f"Avg clustering: {metrics.avg_clustering_coefficient:.3f}\n")
        f.write(f"Num components: {metrics.num_components}\n")
        if metrics.modularity is not None:
            f.write(f"Modularity: {metrics.modularity:.3f}\n")
        f.write("\n")

        f.write("NETWORK ROLES\n")
        f.write("-" * 80 + "\n")
        role_counts = defaultdict(int)
        for role in roles.values():
            role_counts[role] += 1
        for role, count in role_counts.items():
            f.write(f"  {role}: {count}\n")
        f.write("\n")

        f.write("TOP 20 GENES BY BETWEENNESS CENTRALITY\n")
        f.write("-" * 80 + "\n")
        for i, row in df_centrality.head(20).iterrows():
            f.write(f"{row['gene']:15s} betweenness={row['betweenness_centrality']:.4f} "
                   f"role={row['network_role']}\n")

    logger.info(f"✓ Saved summary: {summary_file}")


# ============================================================================
# MAIN WORKFLOW
# ============================================================================

def analyze_ppi_network(candidates_csv: str,
                       output_dir: str = "ppi_networks",
                       top_n: int = 50,
                       make_plots: bool = False) -> Dict:
    """
    Complete PPI network analysis workflow.

    Args:
        candidates_csv: Path to ranked candidates CSV
        output_dir: Output directory for results
        top_n: Number of top candidates to analyze
        make_plots: Whether to generate visualizations

    Returns:
        Dictionary with analysis results
    """
    logger.info("\nStarting PPI Network Analysis (Tier 2-3)")
    logger.info("=" * 80)

    # Load candidates
    df = pd.read_csv(candidates_csv)
    candidates = df["Gene"].head(top_n).tolist()
    candidates_upper = [g.upper() for g in candidates]

    logger.info(f"Analyzing {len(candidates)} candidates")

    # Query STRING
    string_result = query_string_db(candidates)
    if string_result.get("status") != "success":
        logger.error(f"STRING query failed: {string_result.get('message')}")
        return {"status": "error", "message": string_result.get('message')}

    # Build network
    interactions = string_result.get("interactions", [])
    G = build_ppi_network(interactions)

    if len(G.nodes()) < MIN_NETWORK_SIZE:
        logger.warning(f"Network too small ({len(G.nodes())} nodes), skipping analysis")
        return {"status": "warning", "message": "Network too small"}

    # Add attributes
    G = add_node_attributes(G, candidates=candidates_upper,
                           known_markers=KNOWN_PLASTICITY_MARKERS)

    # Compute metrics
    metrics = compute_network_metrics(G)
    centrality_scores = compute_centrality_scores(G)

    # Detect communities
    communities_list = detect_communities_fast(G)
    communities_analysis = analyze_communities(G, communities_list)

    # Add community assignment to centrality scores
    community_map = {}
    for comm_id, comm in enumerate(communities_list):
        for node in comm:
            community_map[node] = comm_id

    for gene in centrality_scores:
        centrality_scores[gene].community = community_map.get(gene)

    # Identify hub genes
    roles = identify_hub_genes(centrality_scores)

    # Generate reports
    output_path = Path(output_dir)
    generate_network_report(G, metrics, centrality_scores, communities_analysis,
                           roles, output_dir)

    # Visualizations
    if make_plots:
        visualize_network_html(G, centrality_scores, roles,
                             str(output_path / "network_interactive.html"))
        plot_network_layout(G, centrality_scores,
                          str(output_path / "network_layout.png"), "spring")

    logger.info("\n" + "=" * 80)
    logger.info("PPI NETWORK ANALYSIS COMPLETE")
    logger.info("=" * 80)
    logger.info(f"Results saved to: {output_dir}")

    return {
        "status": "success",
        "num_nodes": len(G.nodes()),
        "num_edges": len(G.edges()),
        "num_communities": len(communities_list)
    }


# ============================================================================
# CLI & MAIN
# ============================================================================

def main():
    """Main entry point with CLI argument parsing."""
    import argparse

    parser = argparse.ArgumentParser(
        description="PPI Network Analysis for Neural ODE-OT",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Analyze top 50 candidates
  python ppi_network_analyzer.py \\
    --candidates experiments/analysis/novel_candidates_ranked.csv \\
    --output-dir experiments/analysis/ppi_networks/ \\
    --top-n 50 \\
    --make-plots

  # Analyze with custom parameters
  python ppi_network_analyzer.py \\
    --candidates results/candidates.csv \\
    --output-dir results/network/ \\
    --verbose
        """
    )

    parser.add_argument("--candidates", required=True,
                       help="Path to ranked candidates CSV")
    parser.add_argument("--output-dir", default="ppi_networks/",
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

    result = analyze_ppi_network(
        candidates_csv=args.candidates,
        output_dir=args.output_dir,
        top_n=args.top_n,
        make_plots=args.make_plots
    )

    if result.get("status") == "success":
        print(f"\n✓ Analysis complete!")
        print(f"  Nodes: {result['num_nodes']}")
        print(f"  Edges: {result['num_edges']}")
        print(f"  Communities: {result['num_communities']}")
    else:
        print(f"\n✗ Analysis failed: {result.get('message')}")
        exit(1)


if __name__ == "__main__":
    main()
