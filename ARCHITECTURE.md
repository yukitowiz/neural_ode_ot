# System Architecture

Overview of the Neural ODE-OT pipeline structure and module organization.

## 🏗️ Core Architecture

```
unified_pipeline_runner.py (entry point)
    ↓
pipeline/workflow.py (orchestration)
    ├── pipeline/core/data.py          → Load & preprocess data
    ├── pipeline/core/models.py        → Autoencoder + NODE/SDE training
    ├── pipeline/analysis/kinematic.py → Kinematic analysis + clustering
    ├── pipeline/analysis/sindy.py     → SINDy system identification
    └── pipeline/visualization/        → Generate all output plots
        ├── clusters.py
        ├── markers.py
        ├── gene_analysis.py
        ├── trajectories.py
        └── ...

output/exp_XXX_YYYYMMDD_HHMMSS_PID/
    ├── plots/                 (60+ PNG files)
    ├── metrics.json
    ├── sindy_equations.txt
    └── ...
```

## 📦 Module Breakdown

### 1. Core Processing (`pipeline/core/`)

#### `config.py`
- **Purpose**: Configuration loading and validation
- **Classes**: `Config`
- **Key Methods**:
  - `from_yaml(path)` - Load YAML configuration
  - `from_json(path)` - Load JSON configuration
  - `validate()` - Validate all required fields
- **Usage**: Every script starts with `config = Config.from_yaml(...)`
- **Supported Formats**: YAML (47 files), JSON (4 files)

#### `data.py`
- **Purpose**: Data loading, preprocessing, normalization
- **Key Functions**:
  - `load_data(config)` → returns adata (AnnData object)
  - `preprocess_data(adata, config)` → normalization, batch correction
  - `prepare_train_val_split(adata, config)` → train/validation split
- **Output**: AnnData object with counts matrix and metadata
- **Formats Supported**: H5AD, CSV, MTX

#### `models.py`
- **Purpose**: Model definitions and training
- **Classes**:
  - `RobustAutoencoder` - Variational autoencoder
  - `NODE` - Neural Ordinary Differential Equation
  - `SDE` - Stochastic Differential Equation
- **Key Functions**:
  - `train_autoencoder(config)` - Training with tqdm (2 loops)
  - `train_node(config)` - NODE/SDE training with tqdm
  - `run_inference(model, data)` - MC-Dropout sampling
- **Progress Bars**: ✅ tqdm on all training loops
- **Critical**: Model weights saved to checkpoint file

### 2. Analysis (`pipeline/analysis/`)

#### `kinematic.py`
- **Purpose**: Kinematic analysis and UMAP visualization
- **Key Functions**:
  - `analyze_kinematic_flow(predictions)` → velocity fields
  - `compute_flow_statistics()` → vorticity, curvature
  - `plot_kinematic_umap()` → UMAP with flow arrows
- **Output**: UMAP coordinates, velocity vectors
- **Dependencies**: torchdiffeq for trajectory extraction

#### `clustering.py`
- **Purpose**: Cell clustering and cluster-wise analysis
- **Key Functions**:
  - `run_kmeans_clustering(embeddings, n_clusters)` → cluster labels
  - `compute_cluster_statistics()` → per-cluster gene signatures
  - `get_cluster_representative_genes()` → top N genes per cluster
- **Output**: Cluster labels, representative gene indices
- **Linked to**: SINDy analysis (cluster-specific models)

#### `sindy.py`
- **Purpose**: Sparse Identification of Nonlinear Dynamics
- **Key Functions**:
  - `run_cluster_sindy_analysis(data, labels)` - Per-cluster SINDy (with tqdm)
  - `sindy_grid_search(candidates, thresholds)` - Sparsity search (with tqdm)
  - `extract_equations(model)` → human-readable equations
- **Output**: sindy_equations.txt, sindy_cluster_*_equations.txt
- **Critical Note**: Requires explicit time parameter `t = np.arange(...)`
- **Progress Bars**: ✅ tqdm on both main loop and grid search

### 3. Visualization (`pipeline/visualization/`)

#### `clusters.py`
- **Purpose**: Cluster-specific visualizations
- **Functions**:
  - `plot_cluster_summary_panel()` - 4-subplot panel per cluster
  - `plot_cluster_ranked_genes()` - Gene ranking table
  - `plot_cluster_representative_trajectories()` - Top gene trajectories
  - `plot_cluster_top_trajectories()` - Highlighted trajectories (NEW)
- **Output**: cluster_0-7_*.png (32 PNG files)
- **File Pattern**: `plots/cluster_{cluster_id}_{plot_type}.png`

#### `markers.py`
- **Purpose**: Marker gene analysis
- **Functions**:
  - `plot_marker_gene_trajectories()` - Trajectory for known markers
  - `plot_marker_gene_comparison()` - Cluster-wise comparison
  - `plot_target_gene_rank_table()` - Ranking table (NEW)
  - `plot_marker_cluster_summary()` - Per-marker cluster heatmap (NEW)
  - `plot_similar_genes_correlation_heatmap()` - Co-expression (NEW)
- **Output**: marker_*.png, gene_rank_top20.png, similar_*.png
- **File Pattern**: `plots/trajectory_*_MARKER.png` (variable based on marker names)

#### `gene_analysis.py` (NEW)
- **Purpose**: Global gene-level analysis
- **Functions**:
  - `plot_global_ranked_genes_by_variance()` - Variance ranking
  - `plot_gene_rank_top20_barchart()` - Top 20 bar chart
  - `plot_uncertainty_bands_top_genes()` - Confidence bands
- **Output**: global_ranked_genes_by_variance.png, gene_rank_top20.png, uncertainty_bands_top_genes.png
- **Dependencies**: Gene variance statistics from Autoencoder latent space

#### `trajectories.py`
- **Purpose**: General trajectory visualizations
- **Functions**:
  - `plot_phase_portrait()` - 2D phase diagram
  - `plot_trajectory_uncertainty()` - Confidence intervals
- **Output**: trajectory_*.png files

### 4. Export (`pipeline/export/`)

#### `report.py` (NEW)
- **Purpose**: Text-based report generation
- **Functions**:
  - `save_top_gene_ranks_text(rankings, output_file)` - Plain text gene ranking
- **Output**: top20_gene_ranks.txt (plain text)
- **Format**: One gene per line with rank

### 5. Main Orchestration (`pipeline/workflow.py`)

**Purpose**: Coordinates all pipeline components

**Key Flow**:
```python
1. Load config
2. Load & preprocess data
3. Train autoencoder (with tqdm)
4. Train NODE/SDE (with tqdm)
5. Run MC-Dropout inference
6. Analyze kinematic properties
7. Perform clustering
8. Run SINDy analysis (with tqdm)
9. Generate all visualizations (with try-except error handling)
10. Export text reports
11. Save metrics to JSON
```

**Error Handling Pattern**:
```python
try:
    generate_visualization()
    logger.info("Visualization saved")
except Exception as e:
    logger.warning(f"Visualization failed: {e}")
    # Pipeline continues...
```

**Progress Bars** (5 locations):
1. Autoencoder pre-training loop
2. Autoencoder fine-tuning loop
3. NODE/SDE training loop
4. Cluster visualization loop (8 clusters)
5. SINDy per-cluster analysis loop
6. SINDy grid search loop

## 🔄 Data Flow

```
Raw Input Data (H5AD/CSV)
    ↓
Data Loading (data.py)
    ↓ adata
Preprocessing
    ↓ adata_normalized
Autoencoder Training
    ↓ ae_model, latent_z
ODE/SDE Training
    ↓ node_model
MC-Dropout Inference (n_samples=30)
    ↓ pred_x [30, 100, n_cells, n_genes]
Kinematic Analysis
    ├→ velocity fields → UMAP plots
    └→ clustering
       ├→ cluster_labels
       └→ representative genes
           ├→ per-cluster SINDy
           ├→ cluster visualizations
           └→ marker analysis
```

## ⚙️ Configuration Parameters

### Data Section
```yaml
data:
  data_path: "./data/..."
  cell_type_col: "cell_type"
  gene_metadata_file: "./data/gene_metadata.csv"
```

### Autoencoder Section
```yaml
ae:
  hidden_dim: 32              # Encoder hidden dimension
  latent_dim: 16              # Autoencoder output dimension
  robust: true                # Use robust training (MAE loss)
  ae_pretrain_epochs: 10      # Pre-training epochs (if enabled)
  ae_epochs: 50               # Total training epochs
  batch_size: 64
  learning_rate: 0.001
```

### NODE/SDE Section
```yaml
node:
  model_type: "sde"           # "ode" or "sde"
  hidden_dim: 64              # ODE solver hidden dimension
  latent_dim: 16              # Must match AE latent_dim
  time_steps: 100             # T in trajectory
  epochs: 100
  learning_rate: 0.0005
```

### Clustering Section
```yaml
clustering:
  n_clusters: 8
  use_pca: true
  pca_dims: 50
```

### SINDy Section
```yaml
sindy:
  degree: 3                   # Polynomial degree
  threshold: 0.05             # Sparsity threshold
  use_linear: true
```

## 📊 Output Organization

### File Naming Conventions

| Pattern | Example | Generated By |
|---------|---------|--------------|
| `cluster_X_summary_panel.png` | `cluster_0_summary_panel.png` | `clusters.py` |
| `cluster_X_top_trajectories.png` | `cluster_0_top_trajectories.png` | `clusters.py` (NEW) |
| `trajectory_raw_MARKER.png` | `trajectory_raw_CD8.png` | `markers.py` |
| `trajectory_norm_MARKER.png` | `trajectory_norm_CD8.png` | `markers.py` |
| `global_ranked_genes_by_variance.png` | - | `gene_analysis.py` (NEW) |
| `sindy_cluster_X_equations.txt` | `sindy_cluster_0_equations.txt` | `sindy.py` |
| `top20_gene_ranks.txt` | - | `report.py` (NEW) |

## 🔍 Debugging

### Enable Verbose Logging
```python
import logging
logging.basicConfig(level=logging.DEBUG)

# or in config:
python unified_pipeline_runner.py --config ... 2>&1 | tee debug.log
```

### Check Progress in Another Terminal
```bash
# Monitor output directory
watch -n 2 "ls -la results/exp_030*/plots/ | wc -l"

# Check process status
ps aux | grep unified_pipeline

# Check memory usage
nvidia-smi
```

### Verify Intermediate Results
```bash
# After training phase, check checkpoint
ls -la checkpoints/

# After clustering, verify labels
python -c "import json; d=json.load(open('results/exp_030.../metrics.json')); print(d['n_clusters'])"
```

## 🚀 Performance Characteristics

| Component | Time | Bottleneck | Scalability |
|-----------|------|-----------|------------|
| Data Loading | 15-30s | I/O | O(n_cells) |
| Autoencoder | 5-10 min | GPU memory | O(n_genes × hidden_dim) |
| NODE/SDE | 5-10 min | GPU compute | O(epochs × time_steps) |
| Clustering | 1-3 min | CPU | O(n_cells) |
| SINDy | 2-5 min | CPU | O(clusters × n_features^degree) |
| Visualization | 2-5 min | CPU | O(n_plots × n_genes) |

## 📌 Key Implementation Notes

1. **Autoencoder Output**: Bottleneck layer is `latent_dim=16` (must be specified in config)
2. **Time Series**: ODE solver produces `time_steps=100` trajectory points
3. **SINDy Input**: Requires shape `[n_samples, time_steps, n_features]`
4. **Marker Genes**: Specified in config (default: Tier4 markers from Scanpy)
5. **Error Resilience**: Non-critical visualizations won't stop pipeline (by design)

## 🔗 Dependencies

```
torch >= 1.9.0          (Neural networks)
torchdiffeq >= 0.1.1    (ODE solver)
scikit-learn >= 0.24    (K-means, StandardScaler)
umap-learn >= 0.5.3     (Dimensionality reduction)
pysindy >= 1.7.0        (SINDy analysis)
anndata >= 0.7.0        (Single-cell data structure)
numpy >= 1.19.0
pandas >= 1.1.0
matplotlib >= 3.3.0
seaborn >= 0.11.0
tqdm >= 4.50.0          (Progress bars)
```

All specified in `pixi.toml` and `environment.yml`.
