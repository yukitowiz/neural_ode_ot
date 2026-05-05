from target_gene_sets import flatten_target_genes

DEFAULT_CONFIG = {
    "name": "exp_default",
    "seed": 42,
    "data": {
        "gtex_all_h5ad": "./data/gtex.h5ad",
        "gtex_brain_h5ad": "./data/gtex_brain.h5ad",
    },
    "analysis": {
        "target_marker_set": "curated_neuroplasticity_v1",
        "target_markers": flatten_target_genes(),
    },
    "sindy": {
        "threshold": 0.01,
        "degree": 2,
        "alpha": 0.05,
    },
    "node": {
        "model_type": "node",
        "use_covariance_loss": False,
        "cov_loss_weight": 0.1,
    },
    "training": {
        "ae_pretrain_epochs": 30,
        "ae_finetune_epochs": 30,
        "ot_num_bins": 30,
        "node_train_epochs": 150,
        "mc_samples": 30,
    },
    "clustering": {
        "n_clusters": 8,
        "umap_n_neighbors": 15,
        "umap_min_dist": 0.1,
        "umap_metric": "euclidean",
        "random_state": 42,
    },
    "outputs": {
        "save_plots": True,
        "cluster_top_k": 5,
    },
}

# 元のコードの「風格」を再現するプロットスタイル
PLOT_STYLE = {
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.titlesize": 14,
    "axes.labelsize": 12,
    "legend.fontsize": 9,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "axes.linewidth": 1.0,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "axes.grid": True,
    "grid.alpha": 0.3,
    "grid.linestyle": "--"
}

def apply_plot_style():
    import matplotlib.pyplot as plt
    for key, val in PLOT_STYLE.items():
        plt.rcParams[key] = val
