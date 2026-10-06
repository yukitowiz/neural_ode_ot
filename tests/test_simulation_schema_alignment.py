import subprocess
import sys
from pathlib import Path
import anndata as ad
import pytest


def test_simulation_schema_and_gene_symbols(tmp_path):
    sim_script = Path("benchmark/lifelong_wfr_minimax_code/simulate_lifelong_anndata.py").resolve()
    out_dir = tmp_path / "sim_output"

    cmd = [
        sys.executable,
        str(sim_script),
        "--output-root", str(out_dir),
        "--n-genes", "40",
        "--n-samples", "30",
        "--replicates", "1",
        "--scenarios", "uniform",
        "--branch-age", "40.0",
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=True)
    assert res.returncode == 0

    obs_path = out_dir / "uniform" / "replicate_000" / "observations.h5ad"
    truth_path = out_dir / "uniform" / "replicate_000" / "truth_grid.h5ad"

    assert obs_path.exists()
    assert truth_path.exists()

    obs_ad = ad.read_h5ad(obs_path)
    truth_ad = ad.read_h5ad(truth_path)

    # Check real schema required columns
    required_obs_cols = {"age_numerical", "structure_acronym", "batch", "sex"}
    assert required_obs_cols.issubset(set(obs_ad.obs.columns))

    # Check backward compatibility aliases
    compat_cols = {"age_years", "region", "dataset", "age_scaled"}
    assert compat_cols.issubset(set(obs_ad.obs.columns))

    # Check truth grid columns
    assert "age_numerical" in truth_ad.obs.columns
    assert "age_scaled" in truth_ad.obs.columns

    # Check gene symbols: known plasticity markers should be present at the head
    assert obs_ad.var_names[0] == "BDNF"
    assert truth_ad.var_names[0] == "BDNF"
    assert list(obs_ad.var_names) == list(truth_ad.var_names)

    # Check branching ground truth layers
    assert "branch0" in truth_ad.layers
    assert "branch1" in truth_ad.layers
    assert truth_ad.uns.get("branch_age") == 40.0
