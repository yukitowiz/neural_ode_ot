from __future__ import annotations

import os
import warnings
import traceback
import logging
from typing import Optional

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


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
            # Only take top targets to avoid "blacking out" the plot
            successors = list(G.successors(n))
            if len(successors) > 20:
                # Sort by importance if available
                successors = sorted(successors, key=lambda x: G[n][x].get('importance', 0), reverse=True)[:20]
            sub_nodes.update(successors)
        
        G_sub = G.subgraph(list(sub_nodes)).copy()

        plt.figure(figsize=(12, 12))
        pos = nx.spring_layout(G_sub, k=0.8, iterations=50, seed=0)
        
        node_colors = ["red" if n in top_nodes else "skyblue" for n in G_sub.nodes()]
        node_sizes = [300 if n in top_nodes else 100 for n in G_sub.nodes()]
        
        nx.draw_networkx_nodes(G_sub, pos, node_color=node_colors, node_size=node_sizes, alpha=0.8)
        nx.draw_networkx_edges(G_sub, pos, alpha=0.2, edge_color="gray", arrows=True)
        nx.draw_networkx_labels(G_sub, pos, font_size=5, font_family="sans-serif")
        
        plt.title("Top Hub Subnetwork (GRN)")
        plt.axis('off')
        png_path = os.path.join(out_dir, "grn_top_hub_subnetwork.png")
        plt.tight_layout()
        plt.savefig(png_path, dpi=300, bbox_inches='tight')
        plt.close()
    except Exception as e:
        warnings.warn(f"Failed to draw GRN subnetwork: {e}")


def plot_enrichment_map(enrich_res_df: pd.DataFrame, out_dir: str, fname: str = "gsea_enrichment_map.png", top_n: int = 25) -> None:
    """Create an improved enrichment map from gseapy results.

    Filters for top_n terms by Adjusted P-value to avoid 'blacked out' dense networks,
    but also saves a full version for completeness.
    """
    os.makedirs(out_dir, exist_ok=True)
    if enrich_res_df is None or enrich_res_df.empty:
        warnings.warn("Empty enrichment results; skipping enrichment map")
        return

    # Expect a column with gene lists
    possible_cols = [c for c in enrich_res_df.columns if c.lower() in ("genes", "gene_set", "geneset")]
    genes_col = possible_cols[0] if possible_cols else None

    if genes_col is None:
        warnings.warn("Enrichment result does not contain gene lists; skipping enrichment map")
        return

    def _plot_map(df: pd.DataFrame, suffix: str, is_filtered: bool):
        term_sets = {}
        term_pvals = {}
        p_col = "Adjusted P-value" if "Adjusted P-value" in df.columns else "P-value"
        
        for idx, row in df.iterrows():
            term = str(row.get('Term', row.get('term', idx)))
            # Shorten very long terms for the filtered version
            if is_filtered and len(term) > 50:
                term = term[:47] + "..."
            
            raw = row.get(genes_col)
            if isinstance(raw, str):
                s = set([g.strip() for g in raw.split(',') if g.strip()])
            elif isinstance(raw, (list, tuple, set)):
                s = set(raw)
            else:
                s = set()
            if s:
                term_sets[term] = s
                term_pvals[term] = row.get(p_col, 0.05)

        G = nx.Graph()
        for t in term_sets:
            p = term_pvals[t]
            logp = -np.log10(p + 1e-12)
            G.add_node(t, size=len(term_sets[t]), logp=logp)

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
            return

        try:
            plt.figure(figsize=(12, 12) if is_filtered else (16, 16))
            pos = nx.spring_layout(G, k=0.5 if is_filtered else 0.3, iterations=50 if is_filtered else 100, seed=42)
            
            node_sizes = [G.nodes[n].get('size', 10) * (20 if is_filtered else 10) for n in G.nodes()]
            node_colors = [G.nodes[n].get('logp', 0) for n in G.nodes()]
            
            edges = G.edges(data=True)
            weights = [d.get('weight', 0.1) * (3 if is_filtered else 5) for _, _, d in edges]
            
            nodes = nx.draw_networkx_nodes(G, pos, node_size=node_sizes, node_color=node_colors, 
                                           cmap=plt.cm.YlOrRd if is_filtered else plt.cm.tab20, alpha=0.8)
            nx.draw_networkx_edges(G, pos, width=weights, alpha=0.3 if is_filtered else 0.6, edge_color="gray")
            
            labels = nx.draw_networkx_labels(G, pos, font_size=6 if is_filtered else 4, font_family="sans-serif")
            
            if is_filtered:
                plt.colorbar(nodes, label="-log10(Adjusted P-value)")
            plt.title(f'Enrichment Map {"(Top Terms)" if is_filtered else "(Full)"}')
            plt.axis('off')
            plt.tight_layout()
            
            out_fname = fname.replace('.png', f'_{suffix}.png')
            png_path = os.path.join(out_dir, out_fname)
            plt.savefig(png_path, dpi=300, bbox_inches='tight')
            plt.close()
        except Exception as e:
            logger.error(f"Failed to draw enrichment map ({suffix}):\n{traceback.format_exc()}")

    # Plot Full
    _plot_map(enrich_res_df, "full", is_filtered=False)
    
    # Plot Filtered
    df_filtered = enrich_res_df.copy()
    p_col = "Adjusted P-value" if "Adjusted P-value" in df_filtered.columns else "P-value"
    if p_col in df_filtered.columns:
        df_filtered = df_filtered.sort_values(p_col).head(top_n)
    _plot_map(df_filtered, "filtered", is_filtered=True)


def plot_go_summary_barplot(enrich_res_df: pd.DataFrame, out_dir: str, fname: str = "go_enrichment_summary.png", top_n: int = 20) -> None:
    """Simple bar plot of top enrichment terms."""
    os.makedirs(out_dir, exist_ok=True)
    if enrich_res_df is None or enrich_res_df.empty:
        return

    try:
        df = enrich_res_df.copy()
        p_col = "Adjusted P-value" if "Adjusted P-value" in df.columns else "P-value"
        df['-log10p'] = -np.log10(df[p_col] + 1e-12)
        df = df.sort_values('-log10p', ascending=True).tail(top_n)

        plt.figure(figsize=(10, 8))
        plt.barh(df['Term'], df['-log10p'], color='skyblue')
        plt.xlabel("-log10(Adjusted P-value)")
        plt.title(f"Top {top_n} Enriched Terms")
        plt.tight_layout()
        plt.savefig(os.path.join(out_dir, fname), dpi=300, bbox_inches='tight')
        plt.close()
    except Exception as e:
        warnings.warn(f"Failed to draw GO summary barplot: {e}")
