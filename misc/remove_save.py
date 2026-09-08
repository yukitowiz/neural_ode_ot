import re

with open("pipeline/workflow.py", "r") as f:
    content = f.read()

# We will remove the blocks that do `with save_lock:` and `np.save`.
def replace_block(pattern):
    global content
    content = re.sub(pattern, "", content, flags=re.DOTALL)

replace_block(r"                        with save_lock:.*?to cache\.\"\n                            \)")
replace_block(r"                        # distance_matrix = analyzer.compute_integrated_kinematic_distance\(target_trajectory, reg=0.1, method=\"batched\"\)\n                        np.save\(distance_matrix_cache_path, distance_matrix\)")

# Also we can remove the path definitions since they are not used anymore
content = re.sub(r"                        distance_matrix_cache_pos_path = os.path.join\(\n.*?distance_matrix_position\.npy\"\n                        \)\n", "", content, flags=re.DOTALL)
content = re.sub(r"                        distance_matrix_cache_vel_path = os.path.join\(\n.*?distance_matrix_velocity\.npy\"\n                        \)\n", "", content, flags=re.DOTALL)
content = re.sub(r"                        distance_matrix_cache_acc_path = os.path.join\(\n.*?distance_matrix_acceleration\.npy\"\n                        \)\n", "", content, flags=re.DOTALL)
content = re.sub(r"                        distance_matrix_cache_path = os.path.join\(\n.*?distance_matrix_\{target_name\}\.npy\"\n                        \)\n", "", content, flags=re.DOTALL)


with open("pipeline/workflow.py", "w") as f:
    f.write(content)
