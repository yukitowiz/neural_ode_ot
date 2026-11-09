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


def run_downstream_analysis(
    results_dir: str,
    adata_path: str | None = "./data/brain_aging_integrated_filtered.h5ad",
    var_names: list[str] | None = None,
):
    logger = logging.getLogger("DownstreamAnalysis")
    logger.setLevel(logging.INFO)

    downstream_dir = os.path.join(results_dir, "downstream_analysis")
    os.makedirs(downstream_dir, exist_ok=True)

    # 1. Load cluster labels from the results directory
    kinematics_dir = os.path.join(results_dir, "plots", "kinematics")
    pkl_files = glob.glob(os.path.join(kinematics_dir, "cluster_labels_dyn_*.pkl"))
    if not pkl_files:
        logger.error(f"No cluster labels found in {kinematics_dir}.")
        return

    with open(pkl_files[0], "rb") as f:
        cluster_labels = pickle.load(f)

    n_genes = len(cluster_labels)

    # Resolve gene_names
    if var_names is not None:
        gene_names = np.asarray(var_names).tolist()
    elif adata_path is not None and os.path.exists(adata_path):
        logger.info("Loading anndata for gene names...")
        try:
            adata = sc.read_h5ad(adata_path)
            gene_names = np.asarray(adata.var_names.values).tolist()
        except Exception as e:
            logger.warning(f"Failed to read {adata_path}: {e}, falling back to dummy gene names.")
            gene_names = [f"Gene_{i}" for i in range(n_genes)]
    else:
        logger.warning(
            f"No var_names provided and adata_path '{adata_path}' does not exist, falling back to dummy gene names."
        )
        gene_names = [f"Gene_{i}" for i in range(n_genes)]

    if len(gene_names) > n_genes:
        gene_names = gene_names[:n_genes]
    elif len(gene_names) < n_genes:
        gene_names = gene_names + [f"Gene_{i}" for i in range(len(gene_names), n_genes)]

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
