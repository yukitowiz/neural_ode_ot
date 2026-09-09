import sys
from pipeline.config import Config
from pipeline.core.data import load_data
cfg = Config()
cfg.data.use_integrated_data = False
cfg.data.region_column = "tissue_detail"
print("Loading data...")
adata_train, adata_test, x_train, t_train, x_test, t_test = load_data(cfg.data)
print("Train region counts:")
print(adata_train.obs[cfg.data.region_column].value_counts())
print("Test region counts:")
print(adata_test.obs[cfg.data.region_column].value_counts())
