with open("pipeline/core/data.py", "r") as f:
    content = f.read()

content = content.replace("filtered_brain_path = Path(str(brain_path).replace('.h5ad', '_filtered.h5ad'))", "filtered_brain_path = Path(cfg.h5ad_path)")
content = content.replace("import anndata as ad", "")
with open("pipeline/core/data.py", "w") as f:
    f.write(content)
