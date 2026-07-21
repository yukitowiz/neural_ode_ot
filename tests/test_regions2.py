import sys
from pipeline.config import Config
from pipeline.core.data import load_data
cfg = Config()
cfg.data.use_integrated_data = True
cfg.data.region_column = "tissue_detail"
print("Loading data...")
try:
    adata_train, adata_test, x_train, t_train, x_test, t_test = load_data(cfg.data)
    print("Train region counts (tissue_detail):")
    print(adata_train.obs[cfg.data.region_column].value_counts())
except Exception as e:
    print(f"Error with tissue_detail: {e}")

cfg.data.region_column = "region"
try:
    print("Loading data with region column...")
    adata_train, adata_test, x_train, t_train, x_test, t_test = load_data(cfg.data)
    print("Train region counts (region):")
    print(adata_train.obs[cfg.data.region_column].value_counts())
except Exception as e:
    print(f"Error with region: {e}")
