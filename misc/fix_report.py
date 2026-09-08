import re

with open("runners/generate_report.py", "r") as f:
    content = f.read()

# Replace the glob logic to pick only the latest experiment directory
def replace_exp_dirs(match):
    return """def generate_markdown_report():
    print("Generating comprehensive biological comparison report...")
    
    # Get the latest experiment directory
    exp_base_dirs = sorted(glob.glob("exp_031_streamlined_optimal_*_position_leiden_integrated"))
    if not exp_base_dirs:
        print("No experiment directories found.")
        return
    latest_exp_dir = exp_base_dirs[-1]
    print(f"Using latest experiment directory: {latest_exp_dir}")
    
    exp_dirs = [d for d in glob.glob(os.path.join(latest_exp_dir, "*")) if os.path.isdir(d) and not d.endswith("merged_results")]
"""

content = re.sub(r'def generate_markdown_report\(\):\n.*?exp_dirs = \[d for d in glob\.glob\("exp_031_streamlined_optimal_\*_position_leiden_integrated/\*"\) if os\.path\.isdir\(d\) and not d\.endswith\("merged_results"\)\]', replace_exp_dirs, content, flags=re.DOTALL)

with open("runners/generate_report.py", "w") as f:
    f.write(content)
