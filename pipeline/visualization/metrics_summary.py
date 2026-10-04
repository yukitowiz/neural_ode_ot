from __future__ import annotations
import os
import matplotlib.pyplot as plt
import numpy as np


def plot_trajectory_dynamics_quality(
    metrics: dict[str, float],
    pred_traj: np.ndarray | None,
    t_continuous: np.ndarray | None,
    out_dir: str,
) -> str:
    """
    Visualizes trajectory dynamics metrics from pipeline/analysis/metrics.py:
      - EMD (Wasserstein Distance)
      - Smoothness & Continuity
      - Local Continuity (scTRAM metric)
      - Acceleration Profile over time ||d^2z/dt^2||
    Saves to <out_dir>/trajectory_dynamics_quality.png.
    """
    os.makedirs(out_dir, exist_ok=True)
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    # --- Panel 1: Key Dynamics Metrics Bar Plot ---
    ax_bar = axes[0, 0]
    metric_keys = ["emd", "smoothness", "continuity", "local_continuity"]
    metric_labels = [
        "EMD\n(lower better)",
        "Smoothness\n(lower better)",
        "Continuity\n(dispersion)",
        "Local Cont.\n(higher better)",
    ]
    values = [metrics.get(k, 0.0) for k in metric_keys]
    colors = ["tab:red", "tab:orange", "tab:green", "tab:blue"]
    bars = ax_bar.bar(metric_labels, values, color=colors, alpha=0.8, edgecolor="black")
    for bar in bars:
        yval = bar.get_height()
        ax_bar.text(
            bar.get_x() + bar.get_width() / 2.0,
            yval + 0.01 * max(values + [1.0]),
            f"{yval:.3f}",
            ha="center",
            va="bottom",
            fontsize=9,
            fontweight="bold",
        )
    ax_bar.set_title(
        "Dynamics Quality Metrics (pipeline/analysis/metrics.py)",
        fontsize=11,
        fontweight="bold",
    )
    ax_bar.set_ylabel("Metric Value")
    ax_bar.grid(True, alpha=0.3, axis="y")

    # --- Panel 2: Fidelity & Error Metrics ---
    ax_fid = axes[0, 1]
    fid_keys = ["mse", "r2_mean", "r2_median"]
    fid_labels = [
        "MSE\n(error)",
        "R2 Mean\n(fidelity)",
        "R2 Median\n(fidelity)",
    ]
    fid_values = [metrics.get(k, 0.0) for k in fid_keys]
    bars_fid = ax_fid.bar(
        fid_labels,
        fid_values,
        color=["tab:purple", "teal", "tab:cyan"],
        alpha=0.8,
        edgecolor="black",
    )
    for bar in bars_fid:
        yval = bar.get_height()
        ax_fid.text(
            bar.get_x() + bar.get_width() / 2.0,
            yval + 0.01 * max(fid_values + [0.1]),
            f"{yval:.3f}",
            ha="center",
            va="bottom",
            fontsize=9,
            fontweight="bold",
        )
    ax_fid.set_title(
        "Reconstruction Fidelity & Fit Accuracy", fontsize=11, fontweight="bold"
    )
    ax_fid.set_ylabel("Score")
    ax_fid.grid(True, alpha=0.3, axis="y")

    # --- Panel 3: Trajectory Acceleration Profile ||d^2x/dt^2|| ---
    ax_accel = axes[1, 0]
    if pred_traj is not None and t_continuous is not None and len(pred_traj) > 2:
        t_vals = (
            t_continuous
            if isinstance(t_continuous, np.ndarray)
            else t_continuous.cpu().numpy()
        )
        p_traj = (
            pred_traj if isinstance(pred_traj, np.ndarray) else pred_traj.cpu().numpy()
        )
        if p_traj.ndim == 3:
            p_traj = p_traj.mean(axis=1)  # [T, genes]
        dt = np.diff(t_vals)
        dv = np.diff(p_traj, axis=0) / dt[:, None]  # [T-1, genes]
        dt_accel = np.diff(t_vals[:-1])
        accel = np.diff(dv, axis=0) / dt_accel[:, None]  # [T-2, genes]
        accel_norm = np.linalg.norm(accel, axis=1)  # [T-2]
        t_accel = t_vals[1:-1]
        ax_accel.plot(
            t_accel,
            accel_norm,
            color="crimson",
            linewidth=2,
            label="System Acceleration",
        )
        peak_idx = np.argmax(accel_norm)
        ax_accel.axvline(
            t_accel[peak_idx],
            color="red",
            linestyle="--",
            label=f"Peak Accel: {t_accel[peak_idx]:.1f}y",
        )
        ax_accel.set_title(
            "Temporal Acceleration Profile (||d^2x/dt^2||)",
            fontsize=11,
            fontweight="bold",
        )
        ax_accel.set_xlabel("Age (Years)")
        ax_accel.set_ylabel("Acceleration Norm")
        ax_accel.legend(fontsize=9)
    else:
        ax_accel.text(
            0.5,
            0.5,
            "Acceleration profile not available",
            ha="center",
            va="center",
            transform=ax_accel.transAxes,
        )
    ax_accel.grid(True, alpha=0.3)

    # --- Panel 4: Overall Quality Summary ---
    ax_sum = axes[1, 1]
    ax_sum.axis("off")
    summary_text = (
        "=== Trajectory Dynamics Evaluation Summary ===\n\n"
        f"• Distribution Match (EMD):     {metrics.get('emd', 0.0):.4f}\n"
        f"• Second-order Smoothness:       {metrics.get('smoothness', 0.0):.4f}\n"
        f"• Trajectory Continuity:        {metrics.get('continuity', 0.0):.4f}\n"
        f"• Local Continuity (scTRAM):     {metrics.get('local_continuity', 0.0):.4f}\n"
        f"• Hold-out / Overall MSE:        {metrics.get('mse', 0.0):.4f}\n"
        f"• Mean Expression R2 Score:      {metrics.get('r2_mean', 0.0):.4f}\n"
        f"• Median Expression R2 Score:    {metrics.get('r2_median', 0.0):.4f}\n\n"
        "* Note: EMD measures Wasserstein-1 distance to actual donor distributions.\n"
        "* Smoothness measures absence of non-biological sharp bends.\n"
        "* Local Continuity tests consistency across adjacent age steps."
    )
    ax_sum.text(
        0.05,
        0.95,
        summary_text,
        fontsize=10,
        family="monospace",
        verticalalignment="top",
        bbox=dict(
            boxstyle="round,pad=0.6", facecolor="#f0f4f8", edgecolor="#cbd5e1"
        ),
    )

    plt.suptitle(
        "Comprehensive Trajectory Dynamics & Geometry Quality Dashboard",
        fontsize=14,
        fontweight="bold",
    )
    plt.tight_layout()
    out_path = os.path.join(out_dir, "trajectory_dynamics_quality.png")
    plt.savefig(out_path, dpi=300)
    plt.close()
    return out_path


def plot_benchmark_radar_chart(
    methods_metrics: dict[str, dict[str, float]],
    out_dir: str,
) -> str | None:
    """
    Generates a 5-axis radar chart comparing multiple experimental runs.
    Axes (higher is better, normalized 0-1):
      1. Distribution Match (1 - EMD_norm)
      2. Trajectory Smoothness (1 - Smoothness_norm)
      3. Local Continuity (local_continuity)
      4. Gene Fidelity (R2_median)
      5. Training Efficiency (Speed score)
    """
    if len(methods_metrics) < 2:
        return None

    categories = [
        "Dist. Match (1-EMD)",
        "Smoothness",
        "Local Cont.",
        "Gene R2",
        "Train Speed",
    ]
    N = len(categories)
    angles = [n / float(N) * 2 * np.pi for n in range(N)]
    angles += angles[:1]

    fig, ax = plt.subplots(figsize=(8, 8), subplot_kw=dict(polar=True))

    # Normalize across methods
    all_emd = [m.get("emd", 1.0) for m in methods_metrics.values()]
    all_smooth = [m.get("smoothness", 1.0) for m in methods_metrics.values()]
    max_emd, min_emd = max(all_emd), min(all_emd)
    max_sm, min_sm = max(all_smooth), min(all_smooth)

    colors = plt.cm.tab10(np.linspace(0, 1, len(methods_metrics)))

    for i, (name, m) in enumerate(methods_metrics.items()):
        emd_score = 1.0 - (m.get("emd", 1.0) - min_emd) / max(
            max_emd - min_emd, 1e-6
        )
        sm_score = 1.0 - (m.get("smoothness", 1.0) - min_sm) / max(
            max_sm - min_sm, 1e-6
        )
        lc_score = min(max(m.get("local_continuity", 0.5), 0.0), 1.0)
        r2_score = min(max(m.get("r2_median", 0.5), 0.0), 1.0)
        speed_score = min(max(m.get("speed_score", 0.7), 0.0), 1.0)

        values = [emd_score, sm_score, lc_score, r2_score, speed_score]
        values += values[:1]

        ax.plot(
            angles,
            values,
            linewidth=2,
            linestyle="solid",
            label=name,
            color=colors[i],
        )
        ax.fill(angles, values, color=colors[i], alpha=0.1)

    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(categories, fontsize=10, fontweight="bold")
    ax.set_ylim(0, 1.0)
    plt.title(
        "Multi-Method Trajectory Benchmark Radar Comparison",
        fontsize=13,
        fontweight="bold",
        y=1.08,
    )
    plt.legend(loc="upper right", bbox_to_anchor=(1.25, 1.1), fontsize=9)
    plt.tight_layout()

    out_path = os.path.join(out_dir, "benchmark_radar_comparison.png")
    plt.savefig(out_path, dpi=300)
    plt.close()
    return out_path
