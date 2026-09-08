import re

with open("pipeline/analysis/regional.py", "r") as f:
    content = f.read()

# Change return values of run_divergence_simulation
content = content.replace(
    "return z_traj_a, z_traj_b, delta_x",
    "return x_hat_a, x_hat_b, delta_x"
)

# And in run_all_regional_analyses we receive x_a, x_b, delta_x
content = content.replace(
    "z_a, z_b, delta_x = run_divergence_simulation(ae, vf, z0, t_steps, c_a, c_b)",
    "x_a, x_b, delta_x = run_divergence_simulation(ae, vf, z0, t_steps, c_a, c_b)"
)

# And in plot we use x_a, x_b
content = content.replace(
    "plt.plot(t_steps.cpu().numpy(), z_a[:, idx].cpu().numpy(), label=f\"{gene} ({cat_a})\", color=c, linestyle='-')",
    "plt.plot(t_steps.cpu().numpy(), x_a[:, idx].cpu().numpy(), label=f\"{gene} ({cat_a})\", color=c, linestyle='-')"
)
content = content.replace(
    "plt.plot(t_steps.cpu().numpy(), z_b[:, idx].cpu().numpy(), label=f\"{gene} ({cat_b})\", color=c, linestyle='--')",
    "plt.plot(t_steps.cpu().numpy(), x_b[:, idx].cpu().numpy(), label=f\"{gene} ({cat_b})\", color=c, linestyle='--')"
)

with open("pipeline/analysis/regional.py", "w") as f:
    f.write(content)
