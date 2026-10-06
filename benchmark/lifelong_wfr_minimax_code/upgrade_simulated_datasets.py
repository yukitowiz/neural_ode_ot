#!/usr/bin/env python3
"""Upgrade existing simulated AnnData files in-place to match real-world schema.

Updates:
- obs['age_numerical'] = obs['age_years']
- obs['batch'] = obs['dataset']
- obs['structure_acronym'] = mapped region acronym ('MFC', 'DFC', 'HIP', 'CBC')
- obs['sex'] = 'Female' / 'Male'
- var.index and var['gene_symbol'] = real gene symbols (BDNF, NTRK2, ARC, ...)
- truth_grid.h5ad: obs['age_numerical'] and var symbols aligned.
"""
from __future__ import annotations
import argparse
from pathlib import Path
import h5py
import pandas as pd
import anndata as ad

try:
    from simulate_lifelong_anndata import get_gene_names
except ImportError:
    from benchmark.lifelong_wfr_minimax_code.simulate_lifelong_anndata import get_gene_names

REGION_MAP = {
    'cerebellum': 'CBC',
    'frontal_cortex': 'DFC',
    'hippocampus': 'HIP',
    'cortex': 'MFC',
    'CB': 'CB',
    'CBC': 'CBC',
    'DFC': 'DFC',
    'MFC': 'MFC',
    'HIP': 'HIP',
    'AMY': 'AMY',
    'STR': 'STR',
    'V1C': 'V1C',
}

SEX_MAP = {
    'F': 'Female',
    'M': 'Male',
    'Female': 'Female',
    'Male': 'Male',
}


def upgrade_observations(h5_path: Path, gene_symbols: list[str]) -> bool:
    with h5py.File(h5_path, 'r+') as f:
        if 'obs' not in f or 'var' not in f:
            return False
        obs = ad.io.read_elem(f['obs'])
        var = ad.io.read_elem(f['var'])

        modified = False

        if 'age_numerical' not in obs.columns and 'age_years' in obs.columns:
            obs['age_numerical'] = obs['age_years']
            modified = True

        if 'batch' not in obs.columns and 'dataset' in obs.columns:
            obs['batch'] = obs['dataset']
            modified = True

        if 'structure_acronym' not in obs.columns:
            if 'region' in obs.columns:
                obs['structure_acronym'] = [REGION_MAP.get(str(r), str(r)) for r in obs['region']]
            else:
                obs['structure_acronym'] = 'MFC'
            modified = True

        if 'sex' in obs.columns:
            new_sex = [SEX_MAP.get(str(s), str(s)) for s in obs['sex']]
            if list(new_sex) != list(obs['sex']):
                obs['sex'] = new_sex
                modified = True

        if len(var) <= len(gene_symbols) and (var.index[0].startswith('ENSGSIM') or var.index[0].startswith('SIMGENE')):
            symbols = gene_symbols[:len(var)]
            var.index = symbols
            var['gene_symbol'] = symbols
            modified = True

        if modified:
            del f['obs']
            del f['var']
            ad.io.write_elem(f, 'obs', obs)
            ad.io.write_elem(f, 'var', var)
            return True
    return False


def upgrade_truth_grid(h5_path: Path, gene_symbols: list[str]) -> bool:
    with h5py.File(h5_path, 'r+') as f:
        if 'obs' not in f or 'var' not in f:
            return False
        obs = ad.io.read_elem(f['obs'])
        var = ad.io.read_elem(f['var'])

        modified = False

        if 'age_numerical' not in obs.columns and 'age_years' in obs.columns:
            obs['age_numerical'] = obs['age_years']
            modified = True

        if len(var) <= len(gene_symbols) and (var.index[0].startswith('ENSGSIM') or var.index[0].startswith('SIMGENE')):
            symbols = gene_symbols[:len(var)]
            var.index = symbols
            var['gene_symbol'] = symbols
            modified = True

        if modified:
            del f['obs']
            del f['var']
            ad.io.write_elem(f, 'obs', obs)
            ad.io.write_elem(f, 'var', var)
            return True
    return False


def upgrade_directory(root_dir: Path) -> None:
    root_dir = Path(root_dir)
    if not root_dir.exists():
        print(f"Directory not found: {root_dir}")
        return

    obs_files = sorted(root_dir.glob('**/observations.h5ad'))
    truth_files = sorted(root_dir.glob('**/truth_grid.h5ad'))
    print(f"Found {len(obs_files)} observations and {len(truth_files)} truth grids in {root_dir}")

    symbols = get_gene_names(25_000)

    n_obs_upgraded = 0
    for p in obs_files:
        if upgrade_observations(p, symbols):
            n_obs_upgraded += 1
    print(f"Upgraded {n_obs_upgraded}/{len(obs_files)} observations files.")

    n_truth_upgraded = 0
    for p in truth_files:
        if upgrade_truth_grid(p, symbols):
            n_truth_upgraded += 1
    print(f"Upgraded {n_truth_upgraded}/{len(truth_files)} truth grid files.")


def main():
    parser = argparse.ArgumentParser(description="Upgrade simulated AnnData datasets in-place")
    parser.add_argument('dirs', nargs='*', default=[
        'benchmark/lifelong_wfr_minimax_code/simulated_anndata',
        'benchmark/lifelong_transcriptome_simulation_visualization_bundle/simulated_anndata'
    ])
    args = parser.parse_args()
    for d in args.dirs:
        upgrade_directory(Path(d))


if __name__ == '__main__':
    main()
