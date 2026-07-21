import sys
from pipeline.config import Config
from pipeline.core.data import load_data
cfg = Config()
cfg.data.use_integrated_data = True
cfg.data.region_column = "structure_acronym"
print("Loading data...")
adata_train, adata_test, x_train, t_train, x_test, t_test = load_data(cfg.data)
print("Train region counts (structure_acronym):")
print(adata_train.obs[cfg.data.region_column].value_counts())
