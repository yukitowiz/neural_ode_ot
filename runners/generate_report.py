import os
import sys
import glob
import json
import yaml
import argparse
import pandas as pd
import numpy as np
import requests
import ast
import re
import pickle
import scanpy as sc
from collections import defaultdict


def classify_trajectory(traj, ages=np.linspace(20, 80, 100)):
    if np.std(traj) < 1e-6:
        return "Flat (-)"
    traj_norm = (traj - np.min(traj)) / (np.ptp(traj) + 1e-8)
    start_val = traj_norm[0]
    end_val = traj_norm[-1]
    max_idx = np.argmax(traj_norm)
    min_idx = np.argmin(traj_norm)
    max_age = ages[max_idx]
    min_age = ages[min_idx]

    if (
        0.15 < (max_idx / len(traj)) < 0.85
        and (1.0 - start_val) > 0.2
        and (1.0 - end_val) > 0.2
    ):
        return f"Peak @ Age {int(max_age)} (∩)"
    if 0.15 < (min_idx / len(traj)) < 0.85 and start_val > 0.2 and end_val > 0.2:
        return f"Trough @ Age {int(min_age)} (∪)"
    if end_val - start_val > 0.5:
        return "Increasing (↑)"
    if start_val - end_val > 0.5:
        return "Decreasing (↓)"
    return "Complex (~)"


def get_plot_link(rdir, gene):
    # Check known markers dir for different plots
    plots = {}

    # Raw plot
    m_path = os.path.join(rdir, "plots", "markers", f"trajectory_raw_{gene}.png")
    if os.path.exists(m_path):
        plots["raw"] = m_path

    # Violin plot
    v_path = os.path.join(rdir, "plots", "markers", f"trajectory_violin_{gene}.png")
    if os.path.exists(v_path):
        plots["violin"] = v_path

    # Cluster plot (glob for it since we don't know cluster id easily here)
    c_paths = glob.glob(
        os.path.join(rdir, "plots", "markers", f"cluster_*_traj_{gene}.png")
    )
    if c_paths:
        plots["cluster"] = c_paths[0]

    # Check novel markers dir
    if not plots:
        nm_path = os.path.join(
            rdir, "plots", "novel_markers", f"trajectory_raw_{gene}.png"
        )
        if os.path.exists(nm_path):
            plots["raw"] = nm_path

        nmd_path = os.path.join(
            rdir, "plots", "novel_markers", f"trajectory_raw_dot_{gene}.png"
        )
        if os.path.exists(nmd_path):
            plots["raw"] = nmd_path

        v_path = os.path.join(
            rdir, "plots", "novel_markers", f"trajectory_violin_{gene}.png"
        )
        if os.path.exists(v_path):
            plots["violin"] = v_path

        c_paths = glob.glob(
            os.path.join(rdir, "plots", "novel_markers", f"cluster_*_traj_{gene}.png")
        )
        if c_paths:
            plots["cluster"] = c_paths[0]

    links = []
    for k, p in plots.items():
        links.append(f"[{k.capitalize()}]({p})")

    return " ".join(links)


def fetch_gene_summary(gene_symbol):
    try:
        url = f"https://mygene.info/v3/query?q=symbol:{gene_symbol}&fields=summary&species=human"
        response = requests.get(url, timeout=5)
        if response.status_code == 200:
            data = response.json()
            if data.get("hits") and len(data["hits"]) > 0:
                summary = data["hits"][0].get("summary", "")
                if summary:
                    return summary
        return "No summary available in external database."
    except Exception as exc:
        print(f"[STATUS: DEGRADED] fetch_gene_summary failed for {gene_symbol}: {exc}", file=sys.stderr)
        return ""


def get_region_subdirs(d):
    subdirs = [
        os.path.join(d, s)
        for s in os.listdir(d)
        if os.path.isdir(os.path.join(d, s))
        and os.path.exists(os.path.join(d, s, "checkpoints"))
    ]
    if not subdirs and os.path.exists(os.path.join(d, "checkpoints")):
        return [d]
    return subdirs


def load_known_markers():
    markers_file = "./data/known_plasticity_markers.json"
    if os.path.exists(markers_file):
        with open(markers_file, "r") as f:
            data = json.load(f)
            return set(data.get("markers", []))
    return set()


def extract_sindy_genes(sindy_file):
    genes = set()
    if os.path.exists(sindy_file):
        with open(sindy_file, "r") as f:
            content = f.read()
        matches = re.findall(r"\(([A-Za-z0-9._-]+)\)", content)
        if not matches:
            matches = set(re.findall(r"[A-Za-z][A-Za-z0-9_-]+", content))
            stop_words = {"Cluster", "Equations"}
            matches = {m for m in matches if m not in stop_words}
        genes.update(matches)
    return genes


def extract_plot_novel_markers(rdir):
    novel_markers = set()
    plot_dir = os.path.join(rdir, "plots", "novel_markers")
    if os.path.exists(plot_dir):
        files = glob.glob(os.path.join(plot_dir, "trajectory_raw_*.png"))
        for f in files:
            basename = os.path.basename(f)
            if basename.startswith("trajectory_raw_dot_"):
                gene = basename.replace("trajectory_raw_dot_", "").replace(".png", "")
            else:
                gene = basename.replace("trajectory_raw_", "").replace(".png", "")
            novel_markers.add(gene)
    return novel_markers


def format_occurrences(marker, occurrences):
    lines = []
    lines.append(f"**{marker}** (Found in {len(occurrences)} regions):")

    go_groups = defaultdict(list)
    for occ in occurrences:
        go_groups[occ["go"]].append(occ)

    sorted_groups = sorted(go_groups.items(), key=lambda x: len(x[1]), reverse=True)
    total = len(occurrences)
    dominant_go, dominant_occs = sorted_groups[0]
    is_localized = (len(dominant_occs) / total) >= 0.5

    if is_localized:
        lines.append(
            f"  * **Localization**: Highly Consistent (Dominant GO term in {len(dominant_occs)}/{total} regions)"
        )
    else:
        lines.append(
            f"  * **Localization**: Scattered/Divergent (Top GO term only in {len(dominant_occs)}/{total} regions)"
        )

    for go_term, occs in sorted_groups:
        regions_str = ", ".join([f"{o['region']} {o['shape_str']}" for o in occs])
        lines.append(f"  * `{go_term}` ({len(occs)} regions): {regions_str}")

    lines.append("")
    return lines


def generate_report(directories, output_file="model_comparison_report.md"):
    print("Loading global gene list from h5ad...")
    adata = sc.read_h5ad("data/brain_aging_integrated_filtered.h5ad", backed="r")
    var_names = list(adata.var_names)
    gene_to_idx = {g: i for i, g in enumerate(var_names)}
    print(f"Loaded {len(var_names)} genes.")

    report_lines = []
    report_lines.append("# Automated Model Evaluation & Deep-Dive Report\n")
    report_lines.append("## 📊 1. Model Comparison\n")
    report_lines.append(
        "| Experiment | Region | EMD (Dist Fidelity) | Smoothness | SINDy Clusters | OT Unbalanced | Trapping | Covariance Loss | SINDy Method |"
    )
    report_lines.append("|---|---|---|---|---|---|---|---|---|")

    for d in directories:
        exp_name = os.path.basename(d.rstrip("/"))
        exp_prefix = exp_name.split("_2026")[0]
        yaml_files = glob.glob(
            os.path.join("experiments", "configs", f"{exp_prefix}*.yaml")
        )
        unbal = trap = cov = sm = "N/A"
        if yaml_files:
            with open(yaml_files[0], "r") as f:
                cfg = yaml.safe_load(f)
                unbal = str(cfg.get("ot", {}).get("unbalanced", False))
                trap = str(cfg.get("sindy", {}).get("trapping_enabled", False))
                cov = str(cfg.get("ae", {}).get("use_covariance_loss", False))
                sm = str(
                    cfg.get("sindy", {}).get(
                        "differentiation_method", "FiniteDifference"
                    )
                )

        region_dirs = get_region_subdirs(d)
        for rdir in region_dirs:
            # If d is already the region directory (e.g. mfc), then region_name is basename(d)
            region_name = os.path.basename(rdir)
            metrics_file = os.path.join(rdir, "metrics.json")
            emd = smoothness = "N/A"
            if os.path.exists(metrics_file):
                with open(metrics_file, "r") as f:
                    m = json.load(f)
                    emd = f"{m.get('emd', 0):.4f}"
                    smoothness = f"{m.get('smoothness', 0):.4f}"
            summary_csv = os.path.join(
                rdir, "downstream_analysis", "cluster_annotations_summary.csv"
            )
            num_clusters = "N/A"
            if os.path.exists(summary_csv):
                df = pd.read_csv(summary_csv)
                num_clusters = str(len(df))
            report_lines.append(
                f"| {exp_name} | {region_name} | {emd} | {smoothness} | {num_clusters} | {unbal} | {trap} | {cov} | {sm} |"
            )

    report_lines.append("\n")
    report_lines.append(
        "## 🧬 2. Specific Cluster Deep-Dive (SINDy Drivers & Plasticity)\n"
    )

    known_markers_set = load_known_markers()
    cross_regional_known = defaultdict(list)
    cross_regional_sindy_novel = defaultdict(list)
    cross_regional_highvar_novel = defaultdict(list)

    for d in directories:
        exp_name = os.path.basename(d.rstrip("/"))
        region_dirs = get_region_subdirs(d)

        for rdir in region_dirs:
            # If d is already the region directory (e.g. mfc), then region_name is basename(d)
            region_name = os.path.basename(rdir)

            # Load trajectory for this region
            traj_files = glob.glob(
                os.path.join(rdir, "plots", "kinematics", "target_trajectory_*.pkl")
            )
            trajectory_matrix = None
            if traj_files:
                try:
                    with open(traj_files[0], "rb") as f:
                        trajectory_matrix = pickle.load(f)
                except Exception as e:
                    print(f"[WARN] Failed to load trajectory matrix: {e}")

            def get_gene_shape(gene):
                if trajectory_matrix is not None and gene in gene_to_idx:
                    idx = gene_to_idx[gene]
                    if idx < trajectory_matrix.shape[0]:
                        return classify_trajectory(trajectory_matrix[idx, :])
                return "Unknown"

            highvar_novel_genes = extract_plot_novel_markers(rdir)
            for g in highvar_novel_genes:
                shape_str = get_gene_shape(g)
                plot_link = get_plot_link(rdir, g)
                cross_regional_highvar_novel[g].append(
                    {
                        "region": region_name,
                        "go": "High Variance",
                        "cid": -1,
                        "shape_str": f"({shape_str}) {plot_link}",
                    }
                )

            summary_csv = os.path.join(
                rdir, "downstream_analysis", "cluster_annotations_summary.csv"
            )
            if not os.path.exists(summary_csv):
                continue

            df = pd.read_csv(summary_csv)
            has_markers = df[df["Plasticity_Markers"] != "[]"].copy()
            if has_markers.empty:
                continue

            report_lines.append(f"### Experiment: {exp_name} (Region: {region_name})\n")

            for _, row in has_markers.iterrows():
                markers_str = row["Plasticity_Markers"]
                try:
                    markers = ast.literal_eval(markers_str)
                except (SyntaxError, ValueError):  # NO-SILENT-FALLBACK-EXEMPT: benign literal_eval fallback treating plain string as single marker
                    markers = [markers_str]

                term = row["Top_GO_Term"]
                cid = row["Cluster"]
                size = row["Size"]

                sindy_file = os.path.join(rdir, f"sindy_cluster_{cid}_equations.txt")
                sindy_genes = extract_sindy_genes(sindy_file)

                sindy_known = sorted(list(sindy_genes.intersection(known_markers_set)))
                sindy_novel = sorted(list(sindy_genes - known_markers_set))

                # Known Markers annotation
                annotated_markers = []
                for m in markers:
                    shape_str = get_gene_shape(m)
                    plot_link = get_plot_link(rdir, m)
                    annotated_markers.append(f"{m} ({shape_str}) {plot_link}")
                    cross_regional_known[m].append(
                        {
                            "region": region_name,
                            "go": term,
                            "cid": cid,
                            "shape_str": f"({shape_str}) {plot_link}",
                        }
                    )

                # SINDy Novel annotation
                annotated_sindy_novel = []
                for n in sindy_novel[:15]:
                    shape_str = get_gene_shape(n)
                    plot_link = get_plot_link(rdir, n)
                    annotated_sindy_novel.append(f"{n} ({shape_str}) {plot_link}")

                for n in sindy_novel:
                    shape_str = get_gene_shape(n)
                    plot_link = get_plot_link(rdir, n)
                    cross_regional_sindy_novel[n].append(
                        {
                            "region": region_name,
                            "go": term,
                            "cid": cid,
                            "shape_str": f"({shape_str}) {plot_link}",
                        }
                    )

                report_lines.append(f"* **Cluster {cid} (Size: {size} genes)**")
                report_lines.append(f"  * **主要機能 (GO)**: `{term}`")
                report_lines.append(
                    f"  * **クラスター内の既知マーカー**: {', '.join(annotated_markers)}"
                )
                if sindy_known:
                    report_lines.append(
                        f"  * **SINDy Driver Genes (Known)**: {', '.join(sindy_known)}"
                    )
                if annotated_sindy_novel:
                    report_lines.append(
                        f"  * **SINDy Driver Genes (Novel Candidates)**: {', '.join(annotated_sindy_novel)}{'...' if len(sindy_novel) > 15 else ''}"
                    )

    report_lines.append(
        "\n## 🌐 3. Cross-Regional Synthesis (Commonalities & Divergence)\n"
    )

    report_lines.append("### A. Known Plasticity Markers across Regions\n")
    for marker, occurrences in sorted(
        cross_regional_known.items(), key=lambda x: len(x[1]), reverse=True
    ):
        if len(occurrences) > 1:
            report_lines.extend(format_occurrences(marker, occurrences))

    report_lines.append("### B. High-Variance Novel Candidates across Regions\n")
    consistent_highvar = {
        k: v for k, v in cross_regional_highvar_novel.items() if len(v) >= 5
    }
    for novel, occs in sorted(
        consistent_highvar.items(), key=lambda x: len(x[1]), reverse=True
    )[:15]:
        report_lines.extend(format_occurrences(novel, occs))

    report_lines.append("### C. SINDy Novel Drivers across Regions\n")
    consistent_sindy_novels = {
        k: v for k, v in cross_regional_sindy_novel.items() if len(v) >= 2
    }
    for novel, occurrences in sorted(
        consistent_sindy_novels.items(), key=lambda x: len(x[1]), reverse=True
    )[:15]:
        report_lines.extend(format_occurrences(novel, occurrences))

    with open(output_file, "w") as f:
        f.write("\n".join(report_lines))

    print(f"Report generated successfully: {output_file}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dirs", nargs="+", required=True, help="List of experiment result directories"
    )
    parser.add_argument("--output", type=str, default="model_comparison_report.md")
    args = parser.parse_args()
    generate_report(args.dirs, args.output)
