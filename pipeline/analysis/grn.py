from __future__ import annotations

import logging
import os
import traceback
import warnings
from typing import List

import pandas as pd
import matplotlib.pyplot as plt
import networkx as nx
import pickle

from pipeline.utils.status import (
    STATUS_DEGRADED,
    STATUS_FAILED,
    STATUS_NORMAL,
    STATUS_SKIPPED,
    report_status,
)

logger = logging.getLogger(__name__)

try:
    import scanpy as sc
except ImportError:  # NO-SILENT-FALLBACK-EXEMPT: deferred optional import (scanpy); checked at use sites
    sc = None

try:
    import gseapy as gp
except ImportError:  # NO-SILENT-FALLBACK-EXEMPT: deferred optional import (gseapy); run_go_enrichment reports STATUS_SKIPPED if None
    gp = None

try:
    import decoupler as dc
except ImportError:  # NO-SILENT-FALLBACK-EXEMPT: deferred optional import (decoupler); run_decoupler_ulm reports STATUS_SKIPPED if None
    dc = None

try:
    from dask.distributed import Client, LocalCluster
    from arboreto.algo import grnboost2
    from arboreto.utils import load_tf_names as arboreto_load_tf_names
except ImportError:  # NO-SILENT-FALLBACK-EXEMPT: deferred optional import (dask/arboreto); checked in load_tf_names and run_full_grn_inference
    Client = None
    LocalCluster = None
    grnboost2 = None
    arboreto_load_tf_names = None


def _ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def load_tf_names(path: str) -> List[str]:
    """Load TF list from plain text file (one TF symbol per line)."""
    if arboreto_load_tf_names is not None:
        try:
            names = arboreto_load_tf_names(path)
            report_status(
                "grn.load_tf_names",
                STATUS_NORMAL,
                f"Loaded {len(names)} TF names from '{path}' via arboreto.",
                logger_obj=logger,
            )
            return names
        except Exception as e:
            report_status(
                "grn.load_tf_names",
                STATUS_DEGRADED,
                f"arboreto_load_tf_names failed ({e}); falling back to plain-text line parser.",
                fallback_used=True,
                fallback_reason="arboreto_load_tf_names_failed",
                logger_obj=logger,
            )
    # Fallback
    names = []
    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            s = line.strip()
            if not s:
                continue
            names.append(s.split()[0])
    report_status(
        "grn.load_tf_names",
        STATUS_NORMAL,
        f"Loaded {len(names)} TF names from '{path}' via plain-text parser.",
        logger_obj=logger,
    )
    return names


def run_go_enrichment(
    gene_list: List[str], out_dir: str, gene_sets=None
) -> dict | None:
    """Run Enrichr ORA on gene_list using gseapy. Saves results CSV and returns DataFrame-like dict.

    gene_sets: list or str for gseapy; default None will use 'GO_Biological_Process_2021' if available.
    """
    _ensure_dir(out_dir)
    if gp is None:
        report_status(
            "grn.run_go_enrichment",
            STATUS_SKIPPED,
            "gseapy not available; skipping GO enrichment.",
            fallback_used=False,
            fallback_reason="gseapy_unavailable",
            logger_obj=logger,
        )
        return None
    if gene_sets is None:
        gene_sets = "GO_Biological_Process_2021"
    try:
        enr = gp.enrichr(
            gene_list=gene_list, gene_sets=gene_sets, organism="human", outdir=None
        )
        res = enr.res2d
        res.to_csv(os.path.join(out_dir, "go_enrichr_results.csv"), index=False)
        # Attempt making a dotplot and barplot if possible
        try:
            dot_path = os.path.join(out_dir, "go_enrichr_dotplot.png")
            gp.dotplot(
                res,
                figsize=(8, 10),
                title="Enrichr Dotplot",
                cmap="viridis",
                ofname=dot_path,
                cutoff=0.3,
                top_term=30,
            )

            bar_path = os.path.join(out_dir, "go_enrichr_barplot.png")
            gp.barplot(
                res,
                figsize=(8, 10),
                title="Enrichr Barplot",
                color="darkred",
                ofname=bar_path,
                cutoff=0.3,
                top_terms=30,
            )
        except Exception as plot_err:
            report_status(
                "grn.run_go_enrichment",
                STATUS_DEGRADED,
                f"gseapy plotting failed: {plot_err}",
                fallback_used=True,
                fallback_reason="gseapy_plot_failed",
                logger_obj=logger,
            )
        report_status(
            "grn.run_go_enrichment",
            STATUS_NORMAL,
            f"Completed GO enrichment for {len(gene_list)} genes ({len(res)} terms).",
            logger_obj=logger,
        )
        return res
    except Exception as err:
        report_status(
            "grn.run_go_enrichment",
            STATUS_DEGRADED,
            f"gseapy enrichr failed: {err}",
            fallback_used=True,
            fallback_reason="gseapy_enrichr_failed",
            logger_obj=logger,
        )
        logger.error(f"gseapy enrichr failed:\n{traceback.format_exc()}")
        return None


def run_decoupler_ulm(
    adata,
    out_dir: str,
    net_source: str = "collectri",
    organism: str = "human",
    top: int = 500,
) -> pd.DataFrame | None:
    """Run decoupler ULM pathway/TF activity inference and save results.

    adata: AnnData object with .X expression
    net_source: 'progeny', 'collectri', or other signature sources
    Returns the activities DataFrame or None.
    """
    _ensure_dir(out_dir)
    if dc is None:
        report_status(
            "grn.run_decoupler_ulm",
            STATUS_SKIPPED,
            "decoupler not available; skipping decoupler analysis.",
            fallback_used=False,
            fallback_reason="decoupler_unavailable",
            logger_obj=logger,
        )
        return None
    try:
        # Fetch network
        if net_source == "progeny":
            net = dc.op.progeny(organism=organism, top=top)
        elif net_source == "collectri":
            net = dc.op.collectri(organism=organism)
        else:
            net = dc.op.resource(net_source)

        # Run ULM. Force return of activities matrix.
        if hasattr(adata, "X"):
            expr_df = pd.DataFrame(
                adata.X.toarray() if hasattr(adata.X, "toarray") else adata.X,
                index=adata.obs_names,
                columns=adata.var_names,
            )
        else:
            expr_df = adata

        # Run decoupler with DataFrame
        res = dc.mt.ulm(data=expr_df, net=net, verbose=False)

        # dc.mt.ulm usually returns (estimate, pvals) as DataFrames by default if mat is a DataFrame
        if isinstance(res, tuple) and len(res) == 2:
            tf_acts = res[0]
        else:
            tf_acts = res

        # Save results
        if hasattr(tf_acts, "to_csv"):
            tf_acts.to_csv(
                os.path.join(out_dir, f"decoupler_ulm_{net_source}_activities.csv")
            )
            out_df = tf_acts
        else:
            out_df = pd.DataFrame(tf_acts)
            out_df.to_csv(
                os.path.join(out_dir, f"decoupler_ulm_{net_source}_activities.csv")
            )
        report_status(
            "grn.run_decoupler_ulm",
            STATUS_NORMAL,
            f"Completed decoupler ULM ({net_source}) activity inference shape={out_df.shape}.",
            logger_obj=logger,
        )
        return out_df
    except Exception as err:
        report_status(
            "grn.run_decoupler_ulm",
            STATUS_DEGRADED,
            f"decoupler analysis ({net_source}) failed: {err}",
            fallback_used=True,
            fallback_reason="decoupler_ulm_failed",
            logger_obj=logger,
        )
        logger.error(
            f"decoupler analysis ({net_source}) failed:\n{traceback.format_exc()}"
        )
        return None


def run_full_grn_inference(
    adata,
    tf_list_path: str,
    out_dir: str,
    seed: int = 42,
    importance_quantile: float = 0.95,
    client_kwargs: dict | None = None,
) -> dict | None:
    """Run Arboreto GRNBoost2 on full single-cell or bulk data using Dask LocalCluster.

    adata: AnnData object (cells x genes)
    tf_list_path: path to TF list file
    out_dir: directory to save outputs
    importance_quantile: quantile to filter high-confidence edges (e.g. 0.95 for top 5%)
    Returns dict with keys: network_df, high_conf_network, G_grn, top_hubs
    """
    _ensure_dir(out_dir)
    if Client is None or grnboost2 is None:
        report_status(
            "grn.run_full_grn_inference",
            STATUS_SKIPPED,
            "Dask/Arboreto not available; skipping GRN inference.",
            fallback_used=False,
            fallback_reason="dask_arboreto_unavailable",
            logger_obj=logger,
        )
        return None

    # Prepare expression DataFrame (cells x genes)
    try:
        expr = adata.X
        if hasattr(expr, "toarray"):
            expr = expr.toarray()
        expr_df = pd.DataFrame(expr, index=adata.obs_names, columns=adata.var_names)
    except Exception as err:
        report_status(
            "grn.run_full_grn_inference",
            STATUS_FAILED,
            f"Failed to construct expression DataFrame: {err}",
            fallback_used=False,
            fallback_reason="invalid_expression_matrix",
            logger_obj=logger,
        )
        logger.error(
            f"Failed to construct expression DataFrame:\n{traceback.format_exc()}"
        )
        return None

    # Load TFs
    tfs = load_tf_names(tf_list_path)
    valid_tfs = [tf for tf in tfs if tf in expr_df.columns]

    if not valid_tfs:
        report_status(
            "grn.run_full_grn_inference",
            STATUS_SKIPPED,
            "No TFs from provided list found in expression matrix; skipping GRN inference.",
            fallback_used=False,
            fallback_reason="no_valid_tfs_in_expression",
            logger_obj=logger,
        )
        return None

    # Start local Dask cluster
    client = None
    cluster = None
    try:
        cluster = LocalCluster(**(client_kwargs or {}))
        client = Client(cluster)
    except Exception as err:
        report_status(
            "grn.run_full_grn_inference",
            STATUS_FAILED,
            f"Failed to start Dask LocalCluster: {err}",
            fallback_used=False,
            fallback_reason="dask_cluster_failed",
            logger_obj=logger,
        )
        logger.error(f"Failed to start Dask LocalCluster:\n{traceback.format_exc()}")
        return None

    try:
        network = grnboost2(
            expression_data=expr_df,
            tf_names=valid_tfs,
            client_or_address=client,
            seed=seed,
        )
        network_df = pd.DataFrame(network)
        network_csv = os.path.join(out_dir, "grn_network_raw.csv")
        network_df.to_csv(network_csv, index=False)

        # Filter high-confidence edges by importance quantile
        if "importance" not in network_df.columns:
            msg = f"GRNBoost2 output missing 'importance' column (columns={list(network_df.columns)})."
            report_status(
                "grn.run_full_grn_inference",
                STATUS_FAILED,
                msg,
                fallback_used=False,
                fallback_reason="missing_importance_column",
                logger_obj=logger,
            )
            raise KeyError(msg)
        threshold = network_df["importance"].quantile(importance_quantile)
        high_conf = network_df[network_df["importance"] > threshold]

        high_conf_csv = os.path.join(out_dir, "grn_network_high_conf.csv")
        high_conf.to_csv(high_conf_csv, index=False)

        # Build NetworkX DiGraph
        G_grn = nx.from_pandas_edgelist(
            high_conf,
            source="TF",
            target="target",
            edge_attr=["importance"],
            create_using=nx.DiGraph(),
        )

        # Compute out-degree centrality
        out_degree = nx.out_degree_centrality(G_grn)
        top_hubs = sorted(out_degree.items(), key=lambda x: x[1], reverse=True)[:20]

        # Save hubs
        hubs_path = os.path.join(out_dir, "grn_top_hubs.txt")
        with open(hubs_path, "w", encoding="utf-8") as fh:
            for tf, c in top_hubs:
                fh.write(f"{tf}\t{c}\n")

        # Save graph (pickle)
        try:
            with open(os.path.join(out_dir, "grn_graph.pkl"), "wb") as f:
                pickle.dump(G_grn, f)
        except Exception:
            logger.error(f"Failed to save GRN graph:\n{traceback.format_exc()}")

        # Optionally draw small network (top hubs subgraph)
        try:
            top_nodes = [n for n, _ in top_hubs]
            sub_nodes = set(top_nodes)
            for n in top_nodes:
                sub_nodes.update(list(G_grn.successors(n)))
            G_sub = G_grn.subgraph(list(sub_nodes)).copy()
            plt.figure(figsize=(8, 8))
            pos = nx.spring_layout(G_sub, k=0.5, seed=seed)
            node_colors = [
                "red" if n in top_nodes else "skyblue" for n in G_sub.nodes()
            ]
            nx.draw_networkx_nodes(G_sub, pos, node_color=node_colors, node_size=80)
            nx.draw_networkx_edges(G_sub, pos, alpha=0.5)
            nx.draw_networkx_labels(G_sub, pos, font_size=6)
            plt.title("Top Hub Subnetwork (GRN)")
            plt.axis("off")
            plt.tight_layout()
            plt.savefig(os.path.join(out_dir, "grn_top_hub_subnetwork.png"), dpi=300)
            plt.close()
        except Exception as e:
            logger.warning(f"Plotting GRN top hub subnetwork failed: {e}")

        report_status(
            "grn.run_full_grn_inference",
            STATUS_NORMAL,
            f"Completed GRNBoost2 inference: {len(network_df)} total edges, {len(high_conf)} high-confidence edges.",
            logger_obj=logger,
        )
        return {
            "network_df": network_df,
            "high_conf_network": high_conf,
            "G_grn": G_grn,
            "top_hubs": top_hubs,
        }
    finally:
        try:
            if client is not None:
                client.close()
            if cluster is not None:
                cluster.close()
        except Exception as e:
            logger.warning(f"Failed to close dask client/cluster: {e}")
