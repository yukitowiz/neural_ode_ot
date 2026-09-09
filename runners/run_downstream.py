import os
import sys
import argparse
import logging

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from pipeline.core.downstream_analysis import run_downstream_analysis

logging.basicConfig(level=logging.INFO)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--results_dir",
        type=str,
        required=True,
        help="Path to the output directory of an experiment",
    )
    parser.add_argument(
        "--adata_path", type=str, default="./data/brain_aging_integrated_filtered.h5ad"
    )
    args = parser.parse_args()

    # Check if this is a direct output dir (has checkpoints directly)
    if os.path.exists(os.path.join(args.results_dir, "checkpoints")):
        run_downstream_analysis(args.results_dir, args.adata_path)
    else:
        # Iterate over regions
        for region in os.listdir(args.results_dir):
            region_dir = os.path.join(args.results_dir, region)
            if os.path.isdir(region_dir) and os.path.exists(
                os.path.join(region_dir, "checkpoints")
            ):
                logging.info(f"Running downstream analysis for region: {region}")
                try:
                    run_downstream_analysis(region_dir, args.adata_path)
                except Exception as e:
                    logging.error(f"Failed for region {region}: {e}")
