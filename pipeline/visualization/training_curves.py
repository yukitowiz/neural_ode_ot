from __future__ import annotations
import os
import matplotlib.pyplot as plt
import numpy as np


def plot_training_loss_curves(
    ae_history: dict[str, list[float]] | None,
    vf_history: dict[str, list[float]] | None,
    out_dir: str,
) -> str | None:
    """
    Generates training loss curves across Autoencoder and Vector Field training.
    Saves to <out_dir>/training_loss_curves.png.
    """
    if not ae_history and not vf_history:
        return None

    os.makedirs(out_dir, exist_ok=True)
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    # --- Panel 1: Autoencoder Loss ---
    ax_ae = axes[0, 0]
    if ae_history:
        if "pretrain_loss" in ae_history and len(ae_history["pretrain_loss"]) > 0:
            ax_ae.plot(ae_history["pretrain_loss"], label="AE Pretrain (Recon)", color="tab:blue", linestyle="--")
        if "finetune_recon" in ae_history and len(ae_history["finetune_recon"]) > 0:
            ax_ae.plot(ae_history["finetune_recon"], label="AE Finetune Recon", color="tab:blue", linewidth=2)
        if "finetune_cov" in ae_history and len(ae_history["finetune_cov"]) > 0:
            ax_ae.plot(ae_history["finetune_cov"], label="AE Covariance Loss", color="tab:cyan", linewidth=1.5)
        if "finetune_total" in ae_history and len(ae_history["finetune_total"]) > 0:
            ax_ae.plot(ae_history["finetune_total"], label="AE Total Finetune", color="navy", linewidth=2)
    ax_ae.set_title("Autoencoder Training Loss", fontsize=12, fontweight="bold")
    ax_ae.set_xlabel("Epoch")
    ax_ae.set_ylabel("Loss")
    ax_ae.legend(fontsize=9)
    ax_ae.grid(True, alpha=0.3)

    # --- Panel 2: Vector Field Overall Loss (Log Scale) ---
    ax_vf = axes[0, 1]
    if vf_history and "loss" in vf_history and len(vf_history["loss"]) > 0:
        losses = vf_history["loss"]
        ax_vf.plot(losses, label="Vector Field Loss", color="tab:red", linewidth=2)
        ax_vf.set_yscale("log")
    ax_vf.set_title("Vector Field Loss (Log Scale)", fontsize=12, fontweight="bold")
    ax_vf.set_xlabel("Epoch")
    ax_vf.set_ylabel("MSE Loss (Log)")
    ax_vf.legend(fontsize=9)
    ax_vf.grid(True, alpha=0.3)

    # --- Panel 3: Branch Losses (if branched) ---
    ax_br = axes[1, 0]
    has_branches = False
    if vf_history:
        if "branch0_loss" in vf_history and len(vf_history["branch0_loss"]) > 0:
            ax_br.plot(vf_history["branch0_loss"], label="Branch 0 (Baseline)", color="tab:blue", linewidth=2)
            has_branches = True
        if "branch1_loss" in vf_history and len(vf_history["branch1_loss"]) > 0:
            ax_br.plot(vf_history["branch1_loss"], label="Branch 1 (Diverged)", color="tab:orange", linestyle="--", linewidth=2)
            has_branches = True
    if has_branches:
        ax_br.set_title("Branch-Specific Training Losses", fontsize=12, fontweight="bold")
        ax_br.set_yscale("log")
        ax_br.legend(fontsize=9)
    else:
        ax_br.text(0.5, 0.5, "Single Trajectory Mode\n(No Branch Losses)", ha="center", va="center", transform=ax_br.transAxes, fontsize=11, color="gray")
        ax_br.set_title("Branch Losses (N/A)", fontsize=12, fontweight="bold")
    ax_br.set_xlabel("Epoch")
    ax_br.set_ylabel("Loss")
    ax_br.grid(True, alpha=0.3)

    # --- Panel 4: Learned Branch Age Evolution ---
    ax_age = axes[1, 1]
    if vf_history and "branch_age_history" in vf_history and len(vf_history["branch_age_history"]) > 0:
        ages = vf_history["branch_age_history"]
        ax_age.plot(ages, label="Learned Branch Age", color="purple", linewidth=2.5)
        ax_age.axhline(ages[-1], color="purple", linestyle=":", label=f"Final: {ages[-1]:.1f}y")
        ax_age.set_title("Data-Driven Branching Age Evolution", fontsize=12, fontweight="bold")
        ax_age.set_ylabel("Estimated Age (Years)")
        ax_age.legend(fontsize=9)
    else:
        ax_age.text(0.5, 0.5, "Fixed or Single Mode\n(No Age Optimization)", ha="center", va="center", transform=ax_age.transAxes, fontsize=11, color="gray")
        ax_age.set_title("Branching Age Evolution (N/A)", fontsize=12, fontweight="bold")
        ax_age.set_ylabel("Age (Years)")
    ax_age.set_xlabel("Epoch")
    ax_age.grid(True, alpha=0.3)

    plt.suptitle("Comprehensive Training Loss & Dynamics Optimization Curves", fontsize=14, fontweight="bold")
    plt.tight_layout()
    out_path = os.path.join(out_dir, "training_loss_curves.png")
    plt.savefig(out_path, dpi=300)
    plt.close()
    return out_path
