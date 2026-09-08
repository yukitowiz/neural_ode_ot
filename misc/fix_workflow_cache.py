import re

with open("pipeline/workflow.py", "r") as f:
    content = f.read()

# 1. We need to introduce the safe_region suffix and the flag logic.
# First, find where `distance_matrix_cache_pos_path` is defined.

def replacer(match):
    # This matches the distance == "l1" block up to the `else:`
    return """
                self.logger.info(f"Computing/Loading distance matrix for {target_name}...")
                
                safe_region = str(self.cfg.data.target_region).replace(" ", "_").replace("/", "_").lower() if getattr(self.cfg.data, "target_region", None) else "global"
                region_suffix = f"_{safe_region}"

                if distance == "l1":
                    if target_name == "integrated":
                        x_traj, v_traj, a_traj = target_trajectory
                        distance_matrix_cache_pos_path = os.path.join(
                            self.cfg.data.data_root, f"distance_matrix_position{region_suffix}.npy"
                        )
                        distance_matrix_cache_vel_path = os.path.join(
                            self.cfg.data.data_root, f"distance_matrix_velocity{region_suffix}.npy"
                        )
                        distance_matrix_cache_acc_path = os.path.join(
                            self.cfg.data.data_root, f"distance_matrix_acceleration{region_suffix}.npy"
                        )
                        
                        if getattr(self.cfg.outputs, "cache_distance_matrix", False) and os.path.exists(distance_matrix_cache_pos_path) and os.path.exists(distance_matrix_cache_vel_path) and os.path.exists(distance_matrix_cache_acc_path):
                            self.logger.info(f"Loading cached distance matrices for position, velocity, and acceleration...")
                            distance_matrix_pos = np.load(distance_matrix_cache_pos_path)
                            distance_matrix_vel = np.load(distance_matrix_cache_vel_path)
                            distance_matrix_acc = np.load(distance_matrix_cache_acc_path)
                        else:
                            self.logger.info(f"Computing distance matrix for position...")
                            distance_matrix_pos = (
                                analyzer.compute_integrated_kinematic_distance_closed(x_traj)
                            )
                            self.logger.info(f"Computing distance matrix for velocity...")
                            distance_matrix_vel = (
                                analyzer.compute_integrated_kinematic_distance_closed(v_traj)
                            )
                            self.logger.info(f"Computing distance matrix for acceleration...")
                            distance_matrix_acc = (
                                analyzer.compute_integrated_kinematic_distance_closed(a_traj)
                            )
                            
                            if getattr(self.cfg.outputs, "cache_distance_matrix", False):
                                with save_lock:
                                    np.save(distance_matrix_cache_pos_path, distance_matrix_pos)
                                    np.save(distance_matrix_cache_vel_path, distance_matrix_vel)
                                    np.save(distance_matrix_cache_acc_path, distance_matrix_acc)
                                    self.logger.info(f"Saved distance matrices to cache.")

                        distance_matrix = (
                            distance_matrix_pos + distance_matrix_vel + distance_matrix_acc
                        )
                    else:
                        distance_matrix_cache_path = os.path.join(
                            self.cfg.data.data_root, f"distance_matrix_{target_name}{region_suffix}.npy"
                        )
                        if getattr(self.cfg.outputs, "cache_distance_matrix", False) and os.path.exists(distance_matrix_cache_path):
                            self.logger.info(f"Loading cached distance matrix for {target_name}...")
                            distance_matrix = np.load(distance_matrix_cache_path)
                        else:
                            distance_matrix = (
                                analyzer.compute_integrated_kinematic_distance_closed(
                                    target_trajectory
                                )
                            )
                            if getattr(self.cfg.outputs, "cache_distance_matrix", False):
                                with save_lock:
                                    np.save(distance_matrix_cache_path, distance_matrix)
"""

pattern = r"""\s+self\.logger\.info\(f"Computing distance matrix for \{target_name\}\.\.\."\).*?distance_matrix = \(\n\s+distance_matrix_pos \+ distance_matrix_vel \+ distance_matrix_acc\n\s+\)\n\s+else:\n\s+distance_matrix_cache_path = os\.path\.join\(\n\s+self\.cfg\.data\.data_root, f"distance_matrix_\{target_name\}\.npy"\n\s+\)\n\s+distance_matrix = \(\n\s+analyzer\.compute_integrated_kinematic_distance_closed\(\n\s+target_trajectory\n\s+\)\n\s+\)\n\s+# distance_matrix = analyzer.*?np\.save\(distance_matrix_cache_path, distance_matrix\)"""

content = re.sub(pattern, replacer, content, flags=re.DOTALL)

with open("pipeline/workflow.py", "w") as f:
    f.write(content)
