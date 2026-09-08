import re

with open("pipeline/workflow.py", "r") as f:
    content = f.read()

# Replace self.cfg.data.data_root with kinematics_dir for distance_matrix_*.npy saves
content = content.replace(
    'distance_matrix_cache_pos_path = os.path.join(\n                            self.cfg.data.data_root, f"distance_matrix_position.npy"\n                        )',
    'distance_matrix_cache_pos_path = os.path.join(\n                            kinematics_dir, f"distance_matrix_position.npy"\n                        )'
)

content = content.replace(
    'distance_matrix_cache_vel_path = os.path.join(\n                            self.cfg.data.data_root, f"distance_matrix_velocity.npy"\n                        )',
    'distance_matrix_cache_vel_path = os.path.join(\n                            kinematics_dir, f"distance_matrix_velocity.npy"\n                        )'
)

content = content.replace(
    'distance_matrix_cache_acc_path = os.path.join(\n                            self.cfg.data.data_root, f"distance_matrix_acceleration.npy"\n                        )',
    'distance_matrix_cache_acc_path = os.path.join(\n                            kinematics_dir, f"distance_matrix_acceleration.npy"\n                        )'
)

content = content.replace(
    'distance_matrix_cache_path = os.path.join(\n                            self.cfg.data.data_root, f"distance_matrix_{target_name}.npy"\n                        )',
    'distance_matrix_cache_path = os.path.join(\n                            kinematics_dir, f"distance_matrix_{target_name}.npy"\n                        )'
)

with open("pipeline/workflow.py", "w") as f:
    f.write(content)
