import re

with open("runners/generate_report.py", "r") as f:
    content = f.read()

# Fix region name logic
def replace_region_name(match):
    return """        for rdir in region_dirs:
            # If d is already the region directory (e.g. mfc), then region_name is basename(d)
            region_name = os.path.basename(rdir)
"""

content = re.sub(r'        for rdir in region_dirs:\n            region_name = os\.path\.basename\(rdir\) if rdir != d else "global"\n', replace_region_name, content)

with open("runners/generate_report.py", "w") as f:
    f.write(content)
