import sys
import scanpy as sc
import pandas as pd
from pipeline.config import DataConfig
from pipeline.core.data import load_data, _prepare_and_integrate_data

print("Initializing DataConfig...")
cfg = DataConfig()
cfg.data_root = "data"

print("Triggering data pipeline...")
# Calling load_data which will trigger _prepare_and_integrate_data since files are missing
load_data(cfg)

print("\nValidating generated h5ad...")
adata = sc.read_h5ad("data/brain_aging_integrated_filtered_filtered.h5ad", backed='r')
print("Shape:", adata.shape)
print("NaN acronyms:", adata.obs['structure_acronym'].isna().sum())
print("\nDataset counts:")
print(adata.obs['dataset'].value_counts(dropna=False))

print("\nStructure Acronym counts:")
print(adata.obs['structure_acronym'].value_counts(dropna=False))
