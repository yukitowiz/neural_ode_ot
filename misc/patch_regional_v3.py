import re

with open("pipeline/analysis/regional.py", "r") as f:
    content = f.read()

# Fix run_divergence_simulation return
content = content.replace(
    "return x_hat_a, x_hat_b, delta_x",
    "return z_traj_a, z_traj_b, x_hat_a, x_hat_b, delta_x"
)

# Fix run_all_regional_analyses unpacking
content = content.replace(
    "x_a, x_b, delta_x = run_divergence_simulation(ae, vf, z0, t_steps, c_a, c_b)",
    "z_a, z_b, x_a, x_b, delta_x = run_divergence_simulation(ae, vf, z0, t_steps, c_a, c_b)"
)

with open("pipeline/analysis/regional.py", "w") as f:
    f.write(content)
