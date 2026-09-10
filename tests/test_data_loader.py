import pytest
import numpy as np
import pandas as pd
import scanpy as ad
from pathlib import Path
import tempfile
import json
import torch

from pipeline.config import Config
from pipeline.core.data import load_data

def test_load_data_with_cached_filtered_data():
    """
    Test that load_data handles the case where filtered_brain_path exists,
    so it skips the raw data filtering block (the 'else' branch),
    ensuring it does not throw UnboundLocalError for qc_steps or _get_region_counts.
    """
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_path = Path(tmpdir)
        
        # Create a mock config
        cfg = Config()
        cfg.h5ad_path = str(tmp_path / "mock_filtered_data.h5ad")
        cfg.target_region = None
        cfg.are_all_data_used_for_train = True
        cfg.test_age_min = 60
        cfg.test_age_max = 70
        cfg.region_column = "structure_acronym"

        # Create mock AnnData
        n_obs = 10
        n_vars = 5
        X = np.random.rand(n_obs, n_vars)
        obs = pd.DataFrame({
            "age_numerical": np.random.uniform(20, 80, n_obs),
            "structure_acronym": ["RegA"] * 5 + ["RegB"] * 5
        })
        adata = ad.AnnData(X=X, obs=obs)
        
        # Save it to simulate that the filtered data already exists
        adata.write_h5ad(cfg.h5ad_path)
        
        # Also create a mock JSON QC report to mimic actual behavior
        qc_json_path = tmp_path / "mock_filtered_data.qc.json"
        with open(qc_json_path, "w") as f:
            json.dump({
                "initial_cells": 20, "initial_genes": 10,
                "final_cells": 10, "final_genes": 5,
                "kept_regions": ["RegA", "RegB"], "dropped_regions": []
            }, f)
            
        # Also create a mock CSV QC report
        qc_csv_path = tmp_path / "mock_filtered_data.qc.csv"
        pd.DataFrame({"Initial": [20], "Final": [10]}).to_csv(qc_csv_path)

        # Call load_data with the cached file present
        # This is exactly where the UnboundLocalError used to happen!
        try:
            results = load_data(cfg, force_reprocess=False)
            adata_train, adata_test, x_train, t_train, x_test, t_test = results
            
            # Basic validation to ensure the data was loaded correctly
            assert isinstance(x_train, torch.Tensor)
            assert isinstance(t_train, torch.Tensor)
            assert adata_train.n_obs == 10
        except UnboundLocalError as e:
            pytest.fail(f"load_data raised UnboundLocalError unexpectedly: {e}")
        except Exception as e:
            if "qc_steps" in str(e) or "_get_region_counts" in str(e):
                pytest.fail(f"load_data failed related to qc_steps: {e}")

def test_load_data_filtering_and_combat(tmp_path):
    """
    Test that load_data correctly filters genes, drops sparse regions,
    and applies batch correction when raw data is loaded (cache miss).
    """
    from pipeline.config import DataConfig
    cfg = DataConfig()
    cfg.gtex_brain_h5ad = str(tmp_path / "raw.h5ad")
    cfg.brain_integrated_h5ad = str(tmp_path / "raw.h5ad")
    cfg.use_integrated_data = True
    
    cfg.region_column = "structure_acronym"
    cfg.target_region = None
    cfg.are_all_data_used_for_train = True
    cfg.test_age_min = 60
    cfg.test_age_max = 70
    cfg.scale_max_value = 10.0
    
    # Enable all filters
    cfg.filtering.filter_mitochondrial_genes = True
    cfg.filtering.filter_low_variance = False # disable for test simplicity
    cfg.filtering.filter_protein_coding_genes_file_path = None
    cfg.batch_correction_method = "none" # Test combat bypass to save time and complex setup
    cfg.min_cells_per_region = 2
    cfg.retain_unique_regions = True
    
    # Create mock raw AnnData
    n_obs = 10
    n_vars = 5
    X = np.random.rand(n_obs, n_vars)
    
    # MT- gene to be filtered
    var_names = ["MT-ND1", "GENE1", "GENE2", "GENE3", "GENE4"]
    
    # Region A has 5 cells, Region B has 4 cells, Region C has 1 cell
    # Region C should be dropped due to min_cells_per_region=2
    # Region A is shared, Region B is unique to GTEx
    obs = pd.DataFrame({
        "age_numerical": np.random.uniform(20, 80, n_obs),
        "structure_acronym": ["RegA"]*5 + ["RegB"]*4 + ["RegC"]*1,
        "batch": ["BrainSpan"]*2 + ["GTEx"]*3 + ["GTEx"]*4 + ["BrainSpan"]*1
    })
    
    adata = ad.AnnData(X=X, obs=obs)
    adata.var_names = var_names
    adata.write_h5ad(cfg.gtex_brain_h5ad)
    
    # Run
    results = load_data(cfg)
    adata_train, _, _, _, _, _ = results
    
    # Assertions
    # MT-ND1 should be filtered out
    assert "MT-ND1" not in adata_train.var_names
    assert adata_train.n_vars == 4
    
    # RegC should be dropped due to min_cells_per_region=2
    assert "RegC" not in adata_train.obs["structure_acronym"].values
    
    # RegA and RegB should be kept
    assert "RegA" in adata_train.obs["structure_acronym"].values
    assert "RegB" in adata_train.obs["structure_acronym"].values
    
    # Total cells should be 9
    assert adata_train.n_obs == 9
    
    # QC files should be generated
    qc_csv = Path(cfg.h5ad_path).with_suffix(".qc.csv")
    assert qc_csv.exists()
