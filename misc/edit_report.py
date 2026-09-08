import re

with open("runners/generate_report.py", "r") as f:
    content = f.read()

def replace_plot_link(match):
    return """def get_plot_link(rdir, gene):
    # Check known markers dir for different plots
    plots = {}
    
    # Raw plot
    m_path = os.path.join(rdir, "plots", "markers", f"trajectory_raw_{gene}.png")
    if os.path.exists(m_path):
        plots['raw'] = m_path
    
    # Violin plot
    v_path = os.path.join(rdir, "plots", "markers", f"trajectory_violin_{gene}.png")
    if os.path.exists(v_path):
        plots['violin'] = v_path
        
    # Cluster plot (glob for it since we don't know cluster id easily here)
    c_paths = glob.glob(os.path.join(rdir, "plots", "markers", f"cluster_*_traj_{gene}.png"))
    if c_paths:
        plots['cluster'] = c_paths[0]
        
    # Check novel markers dir
    if not plots:
        nm_path = os.path.join(rdir, "plots", "novel_markers", f"trajectory_raw_{gene}.png")
        if os.path.exists(nm_path): plots['raw'] = nm_path
        
        nmd_path = os.path.join(rdir, "plots", "novel_markers", f"trajectory_raw_dot_{gene}.png")
        if os.path.exists(nmd_path): plots['raw'] = nmd_path
        
        v_path = os.path.join(rdir, "plots", "novel_markers", f"trajectory_violin_{gene}.png")
        if os.path.exists(v_path): plots['violin'] = v_path
        
        c_paths = glob.glob(os.path.join(rdir, "plots", "novel_markers", f"cluster_*_traj_{gene}.png"))
        if c_paths: plots['cluster'] = c_paths[0]
        
    links = []
    for k, p in plots.items():
        links.append(f"[{k.capitalize()}]({p})")
        
    return " ".join(links)
"""

content = re.sub(r'def get_plot_link\(rdir, gene\):.*?return ""\n', replace_plot_link, content, flags=re.DOTALL)

with open("runners/generate_report.py", "w") as f:
    f.write(content)
