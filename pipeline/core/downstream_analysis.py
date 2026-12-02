import os
import pickle
import json
import glob
import numpy as np
import pandas as pd
import scanpy as sc
import logging

from experiments.tools.go_enrichment_analyzer import (
    run_multi_enrichment,
    generate_enrichment_csv,
    plot_enrichment_barplot,
)
from pipeline.utils.status import (
    STATUS_DEGRADED,
    STATUS_FAILED,
    STATUS_NORMAL,
    report_status,
)


def run_downstream_analysis(
    results_dir: str,
    adata_path: str | None = "./data/brain_aging_integrated_filtered.h5ad",
    var_names: list[str] | None = None,
    allow_dummy_gene_names: bool = False,
):
    logger = logging.getLogger("DownstreamAnalysis")
    logger.setLevel(logging.INFO)

    downstream_dir = os.path.join(results_dir, "downstream_analysis")
    os.makedirs(downstream_dir, exist_ok=True)

    # 1. Load cluster labels from the results directory
    kinematics_dir = os.path.join(results_dir, "plots", "kinematics")
    pkl_files = glob.glob(os.path.join(kinematics_dir, "cluster_labels_dyn_*.pkl"))
    if not pkl_files:
        report_status(
            "downstream_analysis.run_downstream_analysis",
            STATUS_FAILED,
            f"No cluster labels found in {kinematics_dir}.",
            fallback_used=False,
            fallback_reason="missing_cluster_labels",
            logger_obj=logger,
        )
        raise FileNotFoundError(f"No cluster labels found in {kinematics_dir}.")

    with open(pkl_files[0], "rb") as f:
        cluster_labels = pickle.load(f)

    n_genes = len(cluster_labels)

    # Resolve gene_names
    used_dummy_names = False
    if var_names is not None:
        gene_names = np.asarray(var_names).tolist()
    elif adata_path is not None and os.path.exists(adata_path):
        logger.info("Loading anndata for gene names...")
        try:
            adata = sc.read_h5ad(adata_path)
            gene_names = np.asarray(adata.var_names.values).tolist()
        except Exception as e:
            if not allow_dummy_gene_names:
                report_status(
                    "downstream_analysis.run_downstream_analysis",
                    STATUS_FAILED,
                    f"Failed to read {adata_path}: {e}",
                    fallback_used=False,
                    fallback_reason="adata_read_failed",
                    logger_obj=logger,
                )
                raise RuntimeError(f"Failed to read gene names from {adata_path}: {e}") from e
            used_dummy_names = True
            report_status(
                "downstream_analysis.run_downstream_analysis",
                STATUS_DEGRADED,
                f"Failed to read {adata_path} ({e}); falling back to dummy Gene_0..Gene_{n_genes - 1} names (explicit opt-in).",
                fallback_used=True,
                fallback_reason="dummy_gene_names_fallback",
                logger_obj=logger,
            )
            gene_names = [f"Gene_{i}" for i in range(n_genes)]
    else:
        if not allow_dummy_gene_names:
            report_status(
                "downstream_analysis.run_downstream_analysis",
                STATUS_FAILED,
                f"No var_names provided and adata_path '{adata_path}' does not exist; refusing dummy Gene_i fallback.",
                fallback_used=False,
                fallback_reason="missing_gene_names",
                logger_obj=logger,
            )
            raise FileNotFoundError(
                f"No var_names provided and adata_path '{adata_path}' does not exist. "
                "Pass allow_dummy_gene_names=True to explicitly use dummy Gene_0..Gene_N names."
            )
        used_dummy_names = True
        report_status(
            "downstream_analysis.run_downstream_analysis",
            STATUS_DEGRADED,
            f"No var_names provided and adata_path '{adata_path}' does not exist; falling back to dummy Gene_0..Gene_{n_genes - 1} names (explicit opt-in).",
            fallback_used=True,
            fallback_reason="dummy_gene_names_fallback",
            logger_obj=logger,
        )
        gene_names = [f"Gene_{i}" for i in range(n_genes)]

    if len(gene_names) > n_genes:
        gene_names = gene_names[:n_genes]
    elif len(gene_names) < n_genes:
        if not allow_dummy_gene_names:
            msg = f"gene_names length ({len(gene_names)}) < n_genes ({n_genes}); refusing dummy Gene_i padding."
            report_status(
                "downstream_analysis.run_downstream_analysis",
                STATUS_FAILED,
                msg,
                fallback_used=False,
                fallback_reason="insufficient_gene_names",
                logger_obj=logger,
            )
            raise ValueError(msg)
        used_dummy_names = True
        report_status(
            "downstream_analysis.run_downstream_analysis",
            STATUS_DEGRADED,
            f"gene_names length ({len(gene_names)}) < n_genes ({n_genes}); padding with dummy Gene_i names.",
            fallback_used=True,
            fallback_reason="dummy_gene_names_padding",
            logger_obj=logger,
        )
        gene_names = gene_names + [f"Gene_{i}" for i in range(len(gene_names), n_genes)]

    if not used_dummy_names:
        report_status(
            "downstream_analysis.run_downstream_analysis",
            STATUS_NORMAL,
            f"Resolved {len(gene_names)} real gene names for {n_genes} clustered genes.",
            logger_obj=logger,
        )

    # 2. Load plasticity markers
    markers_file = "./data/known_plasticity_markers.json"
    target_markers = set()
    if os.path.exists(markers_file):
        try:
            with open(markers_file, "r") as f:
                marker_data = json.load(f)
            plasticity_markers = marker_data.get("categories", {}).get("plasticity", [])
            target_markers = set([m for m in plasticity_markers if m in gene_names])
        except Exception as e:
            logger.warning(f"Failed to load plasticity markers from {markers_file}: {e}")

    # 3. Analyze all clusters and annotate them
    cluster_annotations = []

    unique_clusters = np.unique(cluster_labels)
    logger.info(f"Found {len(unique_clusters)} unique clusters.")

    best_cluster_id = -1
    max_overlap = -1

    for cluster_id in unique_clusters:
        if cluster_id == -1:
            continue  # Skip noise

        cluster_genes = [
            gene_names[i]
            for i, label in enumerate(cluster_labels)
            if label == cluster_id
        ]
        if not cluster_genes:
            continue

        overlap_markers = set(cluster_genes).intersection(target_markers)
        if len(overlap_markers) > max_overlap:
            max_overlap = len(overlap_markers)
            best_cluster_id = cluster_id

        logger.info(
            f"--- Analyzing Cluster {cluster_id} ({len(cluster_genes)} genes) ---"
        )
        if overlap_markers:
            logger.info(f"Plasticity Markers found: {overlap_markers}")

        # Run GO enrichment for functional annotation
        enrichment_results = run_multi_enrichment(
            cluster_genes, gene_set_name=f"Cluster_{cluster_id}"
        )

        top_term = "No significant enrichment"
        if enrichment_results:
            # We typically get a dict where keys are database names e.g., 'GO_Biological_Process_2021'
            db_name = list(enrichment_results.keys())[0]
            if enrichment_results[db_name].get("status") == "success":
                results_list = enrichment_results[db_name].get("results", [])
                if results_list:
                    top_term = results_list[0].get("term", "Unknown")

            # Save files
            plot_file = os.path.join(
                downstream_dir, f"cluster_{cluster_id}_enrichment.png"
            )
            csv_file = os.path.join(
                downstream_dir, f"cluster_{cluster_id}_enrichment.csv"
            )
            plot_enrichment_barplot(enrichment_results, output_file=plot_file, top_n=10)
            generate_enrichment_csv(enrichment_results, output_file=csv_file)

        logger.info(f"Top Functional Annotation: {top_term}")

        cluster_annotations.append(
            {
                "Cluster": cluster_id,
                "Size": len(cluster_genes),
                "Plasticity_Markers": list(overlap_markers),
                "Top_GO_Term": top_term,
            }
        )

    # Summarize the findings
    logger.info("==================================================")
    logger.info(
        f"Deep-dive: The cluster most associated with brain plasticity is Cluster {best_cluster_id}"
    )
    logger.info("==================================================")

    summary_df = pd.DataFrame(cluster_annotations)
    summary_csv = os.path.join(downstream_dir, "cluster_annotations_summary.csv")
    summary_df.to_csv(summary_csv, index=False)
    logger.info(f"Saved full cluster annotations summary to {summary_csv}")
