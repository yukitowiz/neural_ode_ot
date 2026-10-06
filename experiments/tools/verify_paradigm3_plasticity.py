import glob
import json
import os
from typing import Any, Dict

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scanpy as sc
import seaborn as sns
import torch

from pipeline.analysis.pathway_plasticity import compute_pathway_activity_trajectories


def load_model_trajectory(exp_pattern: str) -> Dict[str, Any]:
    matches = sorted(glob.glob(exp_pattern))
    if not matches:
        return {}
    exp_dir = matches[-1]
    ckpt_path = os.path.join(exp_dir, "global/checkpoints/pred_x_samples.pt")
    t_path = os.path.join(exp_dir, "global/checkpoints/t_continuous.pt")
    if not (os.path.exists(ckpt_path) and os.path.exists(t_path)):
        return {}
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    t_cont = torch.load(t_path, map_location="cpu", weights_only=False).numpy()
    mean_x = ckpt["mean_pred_x"].numpy()
    return {
        "exp_dir": exp_dir,
        "t": t_cont,
        "x": mean_x,
    }


def main():
    print("=== Paradigm 3 Lifelong Neuroplasticity Cross-Comparison ===")
    with open("data/kegg_neuroplasticity_pathways.json") as f:
        kegg = json.load(f)
    pathways = kegg["pathways"]

    adata = sc.read_h5ad("data/brain_aging_integrated_filtered_combat_global_cov_age_numerical_structure_acronym.h5ad")
    gene_names = list(adata.var_names)

    models = {
        "exp_037 (OT-CFM)": "exp_037_conditional_flow_matching_improved_*",
        "exp_038 (Cond Branched Mixture)": "exp_038_conditional_branched_mixture_improved_*",
        "exp_039 (Cond Branched SB)": "exp_039_conditional_branched_sb_improved_*",
    }

    results = {}
    for m_name, pattern in models.items():
        data = load_model_trajectory(pattern)
        if not data:
            print(f"[{m_name}]: Not yet completed or checkpoint missing.")
            continue
        acts = compute_pathway_activity_trajectories(data["x"], gene_names, pathways)
        results[m_name] = {
            "t": data["t"],
            "acts": acts,
            "dir": data["exp_dir"],
        }
        print(f"[{m_name}]: Loaded from {data['exp_dir']}")

    if not results:
        print("No Paradigm 3 models available yet.")
        return

    # Summary table of dip age and adult rebound value
    summary_rows = []
    for m_name, m_res in results.items():
        t = m_res["t"]
        for p_name, p_act in m_res["acts"].items():
            norm = p_act["norm_activity"]
            raw = p_act["mean_trajectory"]
            # Dip in 5 to 20 range
            mask_dip = (t >= 5.0) & (t <= 20.0)
            dip_age = float(t[mask_dip][np.argmin(norm[mask_dip])]) if np.any(mask_dip) else float(t[np.argmin(norm)])
            dip_val = float(np.min(norm[mask_dip])) if np.any(mask_dip) else float(np.min(norm))
            # Adult value at 45 and 70
            idx_45 = int(np.argmin(np.abs(t - 45.0)))
            idx_70 = int(np.argmin(np.abs(t - 70.0)))
            summary_rows.append({
                "Model": m_name,
                "Pathway": p_name,
                "Dip_Age": round(dip_age, 1),
                "Dip_Norm_Activity": round(dip_val, 3),
                "Adult_45y_Norm": round(float(norm[idx_45]), 3),
                "Old_70y_Norm": round(float(norm[idx_70]), 3),
                "Raw_Dip_Expr": round(float(raw[mask_dip].min() if np.any(mask_dip) else raw.min()), 3),
                "Raw_Adult_45y_Expr": round(float(raw[idx_45]), 3),
            })

    df_summary = pd.DataFrame(summary_rows)
    print("\n=== Pathway Dynamics Summary Table ===")
    print(df_summary.to_string(index=False))

    out_csv = "paradigm3_pathway_dynamics_cross_comparison.csv"
    df_summary.to_csv(out_csv, index=False)
    print(f"Saved comparison table to {out_csv}")

    # Plot cross comparison
    pw_keys = list(pathways.keys())
    fig, axes = plt.subplots(len(pw_keys), 2, figsize=(14, 3.5 * len(pw_keys)), sharex=True)
    colors = sns.color_palette("tab10", n_colors=len(results))

    for row_idx, p_name in enumerate(pw_keys):
        p_title = pathways[p_name].get("title", p_name)
        ax_raw = axes[row_idx, 0]
        ax_norm = axes[row_idx, 1]

        for m_idx, (m_name, m_res) in enumerate(results.items()):
            t = m_res["t"]
            p_res = m_res["acts"][p_name]
            c = colors[m_idx]
            # Raw
            ax_raw.plot(t, p_res["mean_trajectory"], label=m_name, color=c, lw=2.0)
            ax_raw.fill_between(t, p_res["mean_trajectory"] - 0.5 * p_res["std_trajectory"],
                                p_res["mean_trajectory"] + 0.5 * p_res["std_trajectory"], color=c, alpha=0.08)
            # Norm
            ax_norm.plot(t, p_res["norm_activity"], label=m_name, color=c, lw=2.0)

        ax_raw.set_ylabel("Raw Mean Expr")
        ax_raw.set_title(f"{p_title} (Unnormalized Raw)", fontweight="bold")
        ax_raw.grid(True, linestyle="--", alpha=0.4)
        if row_idx == 0:
            ax_raw.legend(loc="upper right", framealpha=0.9)

        ax_norm.set_ylabel("Norm Activity [0, 1]")
        ax_norm.set_title(f"{p_title} (Normalized Activity)", fontweight="bold")
        ax_norm.grid(True, linestyle="--", alpha=0.4)
        if row_idx == 0:
            ax_norm.legend(loc="upper right", framealpha=0.9)

    axes[-1, 0].set_xlabel("Lifelong Age (Years)")
    axes[-1, 1].set_xlabel("Lifelong Age (Years)")
    plt.tight_layout()
    out_png = "paradigm3_pathway_dynamics_cross_comparison.png"
    plt.savefig(out_png, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved cross-comparison figure to {out_png}")


if __name__ == "__main__":
    main()
