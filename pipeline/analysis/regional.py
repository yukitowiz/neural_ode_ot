from __future__ import annotations

import torch
import numpy as np
import pandas as pd
from torchdiffeq import odeint
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import itertools


def run_divergence_simulation(
    ae: torch.nn.Module,
    vf: torch.nn.Module,
    z0: torch.Tensor,
    t_steps: torch.Tensor,
    c_a: torch.Tensor,
    c_b: torch.Tensor,
    method: str = "euler",
):
    """
    Simulates divergent trajectories for two different region conditions from a common initial state.
    """
    ae.eval()
    vf.eval()

    with torch.no_grad():
        # 1. Integrate for region A
        def ode_a(t, z):
            return vf(t, z, c_a)

        z_traj_a = odeint(ode_a, z0, t_steps, method=method).squeeze(1)

        # 2. Integrate for region B
        def ode_b(t, z):
            return vf(t, z, c_b)

        z_traj_b = odeint(ode_b, z0, t_steps, method=method).squeeze(1)

        # 3. Decode to gene expression space
        # Note: c_a/c_b need to be expanded to match the sequence length
        x_hat_a = ae.decode(z_traj_a, c_a.expand(len(t_steps), -1))
        x_hat_b = ae.decode(z_traj_b, c_b.expand(len(t_steps), -1))

        # 4. Compute difference
        delta_x = x_hat_a - x_hat_b

    return z_traj_a, z_traj_b, x_hat_a, x_hat_b, delta_x


def compute_regional_grn_rewiring(
    vf: torch.nn.Module,
    z_t: torch.Tensor,
    c_a: torch.Tensor,
    c_b: torch.Tensor,
    t_val: float = 20.0,
):
    """
    Computes the Jacobian matrix difference (rewiring) between two conditions at a given time point.
    """
    vf.eval()

    # Enable gradients for Jacobian computation
    z_t = z_t.clone().detach().requires_grad_(True)
    t_tensor = torch.tensor(t_val, dtype=torch.float32, device=z_t.device)

    # 1. Jacobian for region A
    def func_a(z):
        return vf(t_tensor, z, c_a)

    J_a = torch.autograd.functional.jacobian(func_a, z_t).squeeze()

    # 2. Jacobian for region B
    def func_b(z):
        return vf(t_tensor, z, c_b)

    J_b = torch.autograd.functional.jacobian(func_b, z_t).squeeze()

    # 3. Compute rewiring
    J_rewiring = J_a - J_b

    return J_a.detach(), J_b.detach(), J_rewiring.detach()


def run_all_regional_analyses(
    ae: torch.nn.Module,
    vf: torch.nn.Module,
    categories: list[str],
    cond_tensors: dict[str, torch.Tensor],
    z0: torch.Tensor,
    t_steps: torch.Tensor,
    output_dir: Path,
    gene_names: list[str],
    t_val_for_jacobian: float = 30.0,
    top_n_genes: int = 20,
):
    """
    Runs pairwise divergence simulations and Jacobian rewiring analysis for all combinations of region conditions.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    pairs = list(itertools.combinations(categories, 2))
    print(f"Running regional analysis for {len(pairs)} pairs of conditions...")

    divergence_results = []

    for cat_a, cat_b in pairs:
        c_a = cond_tensors[cat_a].to(z0.device)
        c_b = cond_tensors[cat_b].to(z0.device)

        # --- A. Regional Divergence Simulation ---
        z_a, z_b, x_a, x_b, delta_x = run_divergence_simulation(
            ae, vf, z0, t_steps, c_a, c_b
        )

        # Compute mean absolute divergence across time for each gene
        mean_abs_div = torch.abs(delta_x).mean(dim=0).cpu().numpy()

        # Get top divergent genes
        top_indices = np.argsort(mean_abs_div)[::-1][:top_n_genes]
        top_genes = [gene_names[i] for i in top_indices]

        # Save results
        pair_name = f"{cat_a}_vs_{cat_b}".replace(" ", "_").replace("/", "_")
        divergence_df = pd.DataFrame(
            {
                "Gene": [gene_names[i] for i in range(len(gene_names))],
                "Mean_Abs_Divergence": mean_abs_div,
            }
        ).sort_values("Mean_Abs_Divergence", ascending=False)
        divergence_df.to_csv(output_dir / f"divergence_{pair_name}.csv", index=False)

        # Plot top divergent genes over time (Difference)
        plt.figure(figsize=(10, 6))
        for idx in top_indices[:5]:  # Plot top 5
            plt.plot(
                t_steps.cpu().numpy(),
                delta_x[:, idx].cpu().numpy(),
                label=gene_names[idx],
            )
        plt.title(f"Trajectory Divergence ({cat_a} - {cat_b})")
        plt.xlabel("Age")
        plt.ylabel("Expression Difference")
        plt.legend()
        plt.tight_layout()
        plt.savefig(output_dir / f"divergence_plot_{pair_name}.png")
        plt.close()

        # Plot top divergent genes over time (Absolute Expression Overlay)
        plt.figure(figsize=(10, 6))
        colors = plt.cm.tab10.colors
        for i, idx in enumerate(top_indices[:5]):  # Plot top 5
            c = colors[i % len(colors)]
            gene = gene_names[idx]
            plt.plot(
                t_steps.cpu().numpy(),
                x_a[:, idx].cpu().numpy(),
                label=f"{gene} ({cat_a})",
                color=c,
                linestyle="-",
            )
            plt.plot(
                t_steps.cpu().numpy(),
                x_b[:, idx].cpu().numpy(),
                label=f"{gene} ({cat_b})",
                color=c,
                linestyle="--",
            )
        plt.title(f"Absolute Expression Trajectories ({cat_a} vs {cat_b})")
        plt.xlabel("Age")
        plt.ylabel("Expression Level (Normalized)")
        plt.legend(bbox_to_anchor=(1.05, 1), loc="upper left")
        plt.tight_layout()
        plt.savefig(output_dir / f"absolute_expression_plot_{pair_name}.png")
        plt.close()

        # --- B. Regional Jacobian Rewiring ---
        # Evaluate Jacobian at a specific typical age (e.g., 30.0)
        # First, find z_t at t_val
        t_idx = (torch.abs(t_steps - t_val_for_jacobian)).argmin()
        z_t = z_a[
            t_idx
        ].unsqueeze(
            0
        )  # Approximate z_t using region A's trajectory, or use a neutral starting point

        J_a, J_b, J_rewiring = compute_regional_grn_rewiring(
            vf, z_t, c_a, c_b, t_val=t_val_for_jacobian
        )

        # Calculate rewiring magnitude for each latent dimension interaction
        rewiring_magnitude = torch.abs(J_rewiring).cpu().numpy()

        # Save the rewiring matrix
        np.save(output_dir / f"jacobian_rewiring_{pair_name}.npy", rewiring_magnitude)

        # Plot heatmap of rewiring
        plt.figure(figsize=(8, 6))
        sns.heatmap(rewiring_magnitude, cmap="Reds")
        plt.title(
            f"Jacobian Rewiring Matrix ({cat_a} vs {cat_b}) at Age {t_val_for_jacobian}"
        )
        plt.xlabel("Target Latent Dim")
        plt.ylabel("Source Latent Dim")
        plt.tight_layout()
        plt.savefig(output_dir / f"jacobian_heatmap_{pair_name}.png")
        plt.close()

        divergence_results.append(
            {
                "Pair": f"{cat_a} vs {cat_b}",
                "Top_Divergent_Genes": ", ".join(top_genes),
                "Max_Rewiring_Magnitude": rewiring_magnitude.max(),
            }
        )

    # Summary report
    summary_df = pd.DataFrame(divergence_results)
    summary_df.to_csv(output_dir / "regional_analysis_summary.csv", index=False)
    print(f"Regional analysis complete. Results saved to {output_dir}")
