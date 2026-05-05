"""Migration example from old monolithic script to new pipeline package."""

from pipeline.config import Config
from pipeline.core import train_autoencoder, train_node
from pipeline.analysis import sindy_grid_search


if __name__ == "__main__":
    print("Old: train_timeseries_uncertainty_merged_tier4_viz.py")
    print("New: use Config + pipeline.workflow.NeuralODEPipeline")
    print("Step-wise migration: load_data -> train_autoencoder -> build_ot_trajectory -> train_node -> analysis")
