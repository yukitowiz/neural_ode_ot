from __future__ import annotations

import os
import warnings
from typing import Optional

import matplotlib.pyplot as plt
import networkx as nx
import pandas as pd


def plot_grn_top_hubs_table(top_hubs: list[tuple[str, float]], out_dir: str, fname: str = "grn_top_hubs.txt") -> None:
    """Save a simple text table and PNG visualization of top hubs.

    top_hubs: list of (TF, centrality)
    """
    os.makedirs(out_dir, exist_ok=True)
    txt_path = os.path.join(out_dir, fname)
    try:
        with open(txt_path, "w", encoding="utf-8") as fh:
            fh.write("TF\tCentrality\n")
            for tf, c in top_hubs:
                fh.write(f"{tf}\t{c}\n")
    except Exception as e:
        warnings.warn(f"Failed to write top hubs text: {e}")

    # Simple bar plot
    try:
        df = pd.DataFrame(top_hubs, columns=["TF", "Centrality"]).set_index("TF")
        ax = df.plot.barh(figsize=(6, max(3, len(df) * 0.4)))
        ax.set_xlabel("Out-degree centrality")
        plt.tight_layout()
        png_path = os.path.join(out_dir, fname.replace('.txt', '.png'))
        plt.savefig(png_path, dpi=300)
        plt.close()
    except Exception as e:
        warnings.warn(f"Failed to draw top hubs barplot: {e}")


import pickle

def plot_grn_top_hub_subnetwork(graph_path: Optional[str], network_df: Optional[pd.DataFrame], out_dir: str, top_n: int = 10) -> None:
    """Plot subnetwork around top hubs. Accepts either a pkl graph_path or a filtered network_df.

    network_df expected columns: ['TF','target','importance']
    """
    os.makedirs(out_dir, exist_ok=True)
    G = None
    try:
        if graph_path and os.path.exists(graph_path):
            with open(graph_path, "rb") as f:
                G = pickle.load(f)
        elif network_df is not None:
            G = nx.from_pandas_edgelist(network_df, source='TF', target='target', edge_attr=['importance'], create_using=nx.DiGraph())
    except Exception as e:
        warnings.warn(f"Failed to load network for visualization: {e}")
        return

    if G is None or G.number_of_nodes() == 0:
        warnings.warn("GRN graph empty; skipping visualization")
        return

    try:
        # compute out-degree centrality and select top_n
        out_deg = nx.out_degree_centrality(G)
        top = sorted(out_deg.items(), key=lambda x: x[1], reverse=True)[:top_n]
        top_nodes = [n for n, _ in top]

        sub_nodes = set(top_nodes)
        for n in top_nodes:
            sub_nodes.update(list(G.successors(n)))
        G_sub = G.subgraph(list(sub_nodes)).copy()

        plt.figure(figsize=(8, 8))
        pos = nx.spring_layout(G_sub, k=0.5, seed=0)
        node_colors = ["red" if n in top_nodes else "skyblue" for n in G_sub.nodes()]
        nx.draw_networkx_nodes(G_sub, pos, node_color=node_colors, node_size=120)
        nx.draw_networkx_edges(G_sub, pos, alpha=0.6)
        nx.draw_networkx_labels(G_sub, pos, font_size=7)
        plt.title("Top Hub Subnetwork (GRN)")
        plt.axis('off')
        png_path = os.path.join(out_dir, "grn_top_hub_subnetwork.png")
        plt.tight_layout()
        plt.savefig(png_path, dpi=300)
        plt.close()
    except Exception as e:
        warnings.warn(f"Failed to draw GRN subnetwork: {e}")


def plot_enrichment_map(enrich_res_df: pd.DataFrame, out_dir: str, fname: str = "gsea_enrichment_map.png") -> None:
    """Create a crude enrichment map from gseapy prerank/enrichr results DataFrame.

    This function builds a graph of terms linked by Jaccard overlap of genes in the "genes" column if available.
    """
    os.makedirs(out_dir, exist_ok=True)
    if enrich_res_df is None or enrich_res_df.empty:
        warnings.warn("Empty enrichment results; skipping enrichment map")
        return

    # Expect a column with gene lists (common names: 'Genes', 'genes', 'term_genes')
    possible_cols = [c for c in enrich_res_df.columns if c.lower() in ("genes", "gene_set", "geneset")]
    genes_col = possible_cols[0] if possible_cols else None

    # If gene list column not present, try to parse from 'Term' or 'Description' (not ideal)
    if genes_col is None:
        warnings.warn("Enrichment result does not contain gene lists; skipping enrichment map")
        return

    # Build sets
    term_sets = {}
    for idx, row in enrich_res_df.iterrows():
        term = str(row.get('Term', row.get('term', idx)))
        raw = row.get(genes_col)
        if isinstance(raw, str):
            s = set([g.strip() for g in raw.split(',') if g.strip()])
        elif isinstance(raw, (list, tuple, set)):
            s = set(raw)
        else:
            s = set()
        if s:
            term_sets[term] = s

    # Build graph by Jaccard overlap
    G = nx.Graph()
    for t in term_sets:
        G.add_node(t, size=len(term_sets[t]))
    terms = list(term_sets.keys())
    for i in range(len(terms)):
        for j in range(i + 1, len(terms)):
            a = term_sets[terms[i]]
            b = term_sets[terms[j]]
            inter = len(a & b)
            union = len(a | b)
            if union == 0:
                continue
            jacc = inter / union
            if jacc > 0.1:  # threshold for an edge
                G.add_edge(terms[i], terms[j], weight=jacc)

    if G.number_of_nodes() == 0:
        warnings.warn("No enrichment terms with gene sets; skipping enrichment map")
        return

    try:
        plt.figure(figsize=(10, 10))
        pos = nx.spring_layout(G, k=0.3)
        sizes = [G.nodes[n].get('size', 10) * 10 for n in G.nodes()]
        weights = [d.get('weight', 0.1) * 5 for _, _, d in G.edges(data=True)]
        nx.draw_networkx_nodes(G, pos, node_size=sizes, node_color=list(range(len(G.nodes()))), cmap=plt.cm.tab20)
        nx.draw_networkx_edges(G, pos, width=weights, alpha=0.6)
        nx.draw_networkx_labels(G, pos, font_size=7)
        plt.title('Enrichment Map')
        plt.axis('off')
        plt.tight_layout()
        png_path = os.path.join(out_dir, fname)
        plt.savefig(png_path, dpi=300)
        plt.close()
    except Exception as e:
        warnings.warn(f"Failed to draw enrichment map: {e}")
