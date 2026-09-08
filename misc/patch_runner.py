with open("runners/unified_pipeline_runner.py", "r") as f:
    content = f.read()

import re
content = re.sub(
    r"regions = adata_tmp\.obs\[cfg\.data\.region_column\]\.unique\(\)",
    r"regions = [r for r in adata_tmp.obs[cfg.data.region_column].unique() if str(r).lower() != 'nan' and r is not None]",
    content
)

with open("runners/unified_pipeline_runner.py", "w") as f:
    f.write(content)
