from __future__ import annotations

import logging
import os
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
import seaborn as sns

logger = logging.getLogger(__name__)

# Standard styling
sns.set_theme(style="whitegrid", font="sans-serif")
plt.rcParams["font.size"] = 10
plt.rcParams["axes.labelsize"] = 11
plt.rcParams["axes.titlesize"] = 12
plt.rcParams["xtick.labelsize"] = 9
plt.rcParams["ytick.labelsize"] = 9
plt.rcParams["legend.fontsize"] = 9
plt.rcParams["figure.titlesize"] = 14


def plot_pathway_lifelong_dynamics(
    act_results: dict[str, dict[str, Any]],
    kin_results: dict[str, dict[str, Any]],
    t_grid: np.ndarray,
    output_path: str,
) -> str:
    """Figure 1: Lifelong raw trajectory, normalized activity, velocity, and acceleration for KEGG pathways.
    Includes both unnormalized absolute expression and [0, 1] normalized relative activity.
    """
    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    fig, axes = plt.subplots(4, 1, figsize=(11, 13), sharex=True)

    colors = sns.color_palette("tab10", n_colors=len(act_results))

    # 1. Raw Absolute Mean Trajectory
    ax0 = axes[0]
    for idx, (p_name, p_res) in enumerate(act_results.items()):
        c = colors[idx]
        title = p_res.get("title", p_name)
        mean_traj = p_res["mean_trajectory"]
        std_traj = p_res["std_trajectory"]
        ax0.plot(t_grid, mean_traj, label=f"{title} (cov: {p_res['coverage_ratio']:.0%})", color=c, lw=2.2)
        ax0.fill_between(t_grid, mean_traj - 0.5 * std_traj, mean_traj + 0.5 * std_traj, color=c, alpha=0.1)

    ax0.set_ylabel("Mean Expression (Raw)")
    ax0.set_title("A. Lifelong Absolute Expression Across KEGG Neuroplasticity Pathways", fontweight="bold")
    ax0.legend(loc="upper right", framealpha=0.9)

    # 2. Normalized Activity Trajectory [0, 1]
    ax1 = axes[1]
    for idx, (p_name, p_res) in enumerate(act_results.items()):
        c = colors[idx]
        title = p_res.get("title", p_name)
        act = p_res["norm_activity"]
        ax1.plot(t_grid, act, label=title, color=c, lw=2.2)

    ax1.set_ylabel("Normalized Activity [0, 1]")
    ax1.set_title("B. Normalized Activity Dynamics (Scaled [0, 1])", fontweight="bold")

    # 3. Velocity (dx/dt)
    ax2 = axes[2]
    for idx, (p_name, k_res) in enumerate(kin_results.items()):
        c = colors[idx]
        title = act_results[p_name].get("title", p_name)
        v = k_res["mean_velocity"]
        ax2.plot(t_grid, v, label=title, color=c, lw=1.8)
        # Mark peak velocity
        pv_age = k_res["peak_velocity_age"]
        ax2.axvline(pv_age, color=c, linestyle=":", alpha=0.5)

    ax2.axhline(0, color="black", linestyle="--", lw=1.0, alpha=0.7)
    ax2.set_ylabel("Rate of Change (Velocity)")
    ax2.set_title("C. Velocity Dynamics & Turning Points", fontweight="bold")

    # 4. Acceleration (d2x/dt2)
    ax3 = axes[3]
    for idx, (p_name, k_res) in enumerate(kin_results.items()):
        c = colors[idx]
        title = act_results[p_name].get("title", p_name)
        a = k_res["mean_acceleration"]
        ax3.plot(t_grid, a, label=title, color=c, lw=1.8)

    ax3.axhline(0, color="black", linestyle="--", lw=1.0, alpha=0.7)
    ax3.set_xlabel("Lifelong Age (Normalized / Years)")
    ax3.set_ylabel("Acceleration (d²x/dt²)")
    ax3.set_title("D. Acceleration & Critical Windows (Inflection Points)", fontweight="bold")

    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()
    logger.info(f"Saved lifelong plasticity dynamics plot to {output_path}")
    return output_path


def plot_pathway_raw_expression_dynamics(
    act_results: dict[str, dict[str, Any]],
    t_grid: np.ndarray,
    output_path: str,
) -> str:
    """Dedicated Figure: Unnormalized absolute lifelong expression trajectories for KEGG pathways."""
    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    fig, ax = plt.subplots(figsize=(11, 6))

    colors = sns.color_palette("tab10", n_colors=len(act_results))

    for idx, (p_name, p_res) in enumerate(act_results.items()):
        c = colors[idx]
        title = p_res.get("title", p_name)
        mean_traj = p_res["mean_trajectory"]
        std_traj = p_res["std_trajectory"]
        ax.plot(t_grid, mean_traj, label=f"{title} (cov: {p_res['coverage_ratio']:.0%})", color=c, lw=2.4)
        ax.fill_between(t_grid, mean_traj - 0.5 * std_traj, mean_traj + 0.5 * std_traj, color=c, alpha=0.12)

    ax.set_xlabel("Lifelong Age (Years / Continuous Grid)", fontweight="bold")
    ax.set_ylabel("Mean Expression (Absolute Scale)", fontweight="bold")
    ax.set_title("Lifelong Neuroplasticity Pathways Absolute Expression Dynamics (Unnormalized)", fontweight="bold", fontsize=13)
    ax.legend(loc="upper right", framealpha=0.9)
    ax.grid(True, linestyle="--", alpha=0.5)

    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()
    logger.info(f"Saved raw plasticity dynamics plot to {output_path}")
    return output_path


def plot_pathway_regional_heterochrony(
    regional_scores: dict[str, dict[str, float]],
    pathways: dict[str, Any],
    output_path: str,
) -> str:
    """Figure 2: Regional heterochrony and radar chart of neuroplasticity pathways across brain structures."""
    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    regions = sorted(list(regional_scores.keys()))
    if len(regions) == 0:
        logger.warning("No regional scores available for heterochrony plot.")
        return output_path

    pathway_keys = list(pathways.keys())
    pathway_labels = [pathways[k].get("title", k).split("(")[0].strip() for k in pathway_keys]

    fig = plt.figure(figsize=(12, 6))

    # Left: Bar chart across regions
    ax_bar = fig.add_subplot(1, 2, 1)
    df_data = []
    for reg in regions:
        for p_key, p_lbl in zip(pathway_keys, pathway_labels):
            df_data.append({
                "Region": reg,
                "Pathway": p_lbl,
                "Mean Activity": regional_scores[reg].get(p_key, 0.0)
            })
    df_plot = pd.DataFrame(df_data)
    sns.barplot(data=df_plot, x="Region", y="Mean Activity", hue="Pathway", ax=ax_bar, palette="viridis")
    ax_bar.set_title("A. Mean Pathway Activity by Brain Region", fontweight="bold")
    ax_bar.set_ylabel("Activity Score")
    ax_bar.legend(bbox_to_anchor=(1.02, 1), loc="upper left", borderaxespad=0.0)

    # Right: Radar / Polar plot of Regional Plasticity Fingerprint
    ax_polar = fig.add_subplot(1, 2, 2, polar=True)
    N = len(pathway_labels)
    angles = [n / float(N) * 2 * np.pi for n in range(N)]
    angles += angles[:1]  # Complete the circle

    colors = sns.color_palette("Set2", n_colors=len(regions))
    for idx, reg in enumerate(regions):
        values = [regional_scores[reg].get(pk, 0.0) for pk in pathway_keys]
        values += values[:1]
        ax_polar.plot(angles, values, lw=2, label=reg, color=colors[idx])
        ax_polar.fill(angles, values, color=colors[idx], alpha=0.15)

    ax_polar.set_xticks(angles[:-1])
    ax_polar.set_xticklabels(pathway_labels, size=9)
    ax_polar.set_title("B. Regional Plasticity Profile Fingerprint", fontweight="bold", pad=20)
    ax_polar.legend(loc="upper right", bbox_to_anchor=(1.25, 1.1))

    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()
    logger.info(f"Saved regional plasticity heterochrony plot to {output_path}")
    return output_path


def plot_pathway_bifurcation_divergence(
    df_divergent_genes: pd.DataFrame,
    pathway_divergence: dict[str, dict[str, Any]],
    output_path: str,
) -> str:
    """Figure 3: Plasticity bifurcation divergence timeline and early warning driver ranking."""
    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(13, 6))

    # Left: Pathway Divergence Comparison
    ax0 = axes[0]
    p_names = list(pathway_divergence.keys())
    div_ages = [pathway_divergence[p]["earliest_divergence_age"] for p in p_names]
    max_mags = [pathway_divergence[p]["max_divergence_magnitude"] for p in p_names]

    y_pos = np.arange(len(p_names))
    ax0.barh(y_pos, max_mags, color=sns.color_palette("mako", len(p_names)), alpha=0.85)
    ax0.set_yticks(y_pos)
    ax0.set_yticklabels([p.replace("_", " ").title() for p in p_names])
    ax0.set_xlabel("Max Trajectory Divergence (Healthy vs Degenerative)")
    ax0.set_title("A. Pathway-Level Aging Divergence Magnitude", fontweight="bold")

    # Annotate earliest divergence age
    for i, (mag, age) in enumerate(zip(max_mags, div_ages)):
        age_str = f"Div Age: {age:.2f}" if not np.isnan(age) else "No Div"
        ax0.text(mag * 0.5, i, age_str, va="center", color="white", fontweight="bold", fontsize=9)

    # Right: Top Divergent Genes
    ax1 = axes[1]
    if not df_divergent_genes.empty:
        top_genes = df_divergent_genes.head(15).copy()
        sns.barplot(
            data=top_genes,
            x="max_divergence_magnitude",
            y="gene",
            hue="earliest_divergence_age",
            palette="flare",
            dodge=False,
            ax=ax1,
        )
        ax1.set_xlabel("Divergence Magnitude")
        ax1.set_ylabel("Gene")
        ax1.set_title("B. Top 15 Plasticity Bifurcation Driver Genes", fontweight="bold")
    else:
        ax1.text(0.5, 0.5, "No Divergence Data Available", ha="center", va="center")
        ax1.set_title("B. Top Bifurcation Drivers", fontweight="bold")

    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()
    logger.info(f"Saved bifurcation divergence plot to {output_path}")
    return output_path


def plot_pathway_cascade_network(
    sindy_detailed_pairs: list[dict[str, Any]],
    output_path: str,
) -> str:
    """Figure 4: Overlay graph comparing KEGG canonical interactions with SINDy/GRN discovered dynamics."""
    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    if not sindy_detailed_pairs:
        logger.warning("No detailed SINDy pairs available for cascade network plot.")
        return output_path

    G = nx.DiGraph()

    edge_colors = []
    edge_styles = []
    edge_weights = []

    for item in sindy_detailed_pairs:
        src = item["source"]
        tgt = item["target"]
        is_match = item["is_concordant"]
        weight = abs(item.get("sindy_weight", 1.0))

        G.add_edge(src, tgt, concordant=is_match, weight=weight)
        if is_match:
            edge_colors.append("#2ca02c")  # Concordant Green
            edge_styles.append("-")
        else:
            edge_colors.append("#d62728")  # Discordant / Attenuated Red
            edge_styles.append("--")
        edge_weights.append(max(min(weight * 2.0, 3.5), 1.0))

    fig, ax = plt.subplots(figsize=(10, 8))
    pos = nx.spring_layout(G, seed=42, k=1.2)

    # Draw nodes
    nx.draw_networkx_nodes(G, pos, ax=ax, node_color="#e0ecf4", node_size=1800, edgecolors="#2b8cbe", linewidths=2.0)
    nx.draw_networkx_labels(G, pos, ax=ax, font_size=10, font_weight="bold")

    # Draw edges with concordant / discordant styling
    for edge, color, style, width in zip(G.edges(), edge_colors, edge_styles, edge_weights):
        nx.draw_networkx_edges(
            G,
            pos,
            edgelist=[edge],
            edge_color=color,
            style=style,
            width=width,
            arrowsize=20,
            connectionstyle="arc3,rad=0.15",
            ax=ax,
        )

    ax.set_title("Signal Cascade: KEGG Ground Truth vs SINDy Discovered Weights\n(Green: Concordant Sign, Red: Discordant / Suppressed)", fontweight="bold")
    ax.axis("off")

    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()
    logger.info(f"Saved cascade network plot to {output_path}")
    return output_path
