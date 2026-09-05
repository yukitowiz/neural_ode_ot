# Neural ODE-OT: Time Series Dynamics with Optimal Transport

A unified deep learning framework for analyzing temporal single-cell gene expression using Neural ODEs and Optimal Transport theory.

## 📋 Quick Links

- **[Execution Guide](./PIPELINE_EXECUTION_GUIDE.md)** - How to run the pipeline (primary reference)
- **[System Architecture](./ARCHITECTURE.md)** - Code structure and module organization
- **[Research Context](./RESEARCH_FOUNDATION.md)** - Scientific background and key papers

## 🎯 Project Status

✅ **Production Ready** (as of 2026-05-06)

### Current Framework
- **Unified Pipeline**: Both `modules/` and `pipeline/` frameworks merged
- **Execution Entry**: `python unified_pipeline_runner.py --config <config>`
- **Output Compatibility**: 67+ files match original Modules implementation
- **Progress Tracking**: tqdm progress bars on all long-running operations

## 🚀 Quick Start

### 1. Setup Environment
```bash
pixi install
```

### 2. Run Pipeline
```bash
python unified_pipeline_runner.py \
  --config ./experiments/configs/exp_030_node_sde_strong.yaml \
  --out_dir ./results
```

#### Partial Execution / Resuming
You can easily skip heavy parts of the pipeline (like model training) or run only specific analyses without modifying the YAML configs:

```bash
# Skip model training (will automatically load checkpoints from out_dir)
python unified_pipeline_runner.py --config config.yaml --skip_stages train_models

# Run ONLY clustering and visualizations
python unified_pipeline_runner.py --config config.yaml --only_stages clustering visualization

# Run ONLY the data generation step (skip everything else)
python unified_pipeline_runner.py --config config.yaml --only_stages none
```

*Available stages: `train_models`, `evaluate_metrics`, `clustering`, `sindy`, `grn`, `causal`, `visualization`*


### 3. Expected Output
```
[2026-05-06 HH:MM:SS] [INFO] Loading data [0/221]
[2026-05-06 HH:MM:SS] [INFO] Training autoencoder (robust)
Autoencoder Fine-tuning:  100%|██████████| 100/100 [01:23<00:00, 0.84s/it]
[2026-05-06 HH:MM:SS] [INFO] Training SDE
Training SDE:  100%|██████████| 100/100 [02:15<00:00, 1.35s/it]
...
```

Output directory: `results/exp_030_node_sde_strong_YYYYMMDD_HHMMSS_PID/`

## 📁 Project Structure

```
neural_ode_ot/
├── pipeline/                      # Primary execution framework
│   ├── core/
│   │   ├── models.py             # Autoencoder, NODE, SDE
│   │   ├── config.py             # Configuration loading
│   │   └── data.py               # Data loading & preprocessing
│   ├── analysis/
│   │   ├── kinematic.py          # Kinematic analysis
│   │   ├── clustering.py         # K-means clustering
│   │   └── sindy.py              # SINDy system identification
│   ├── visualization/
│   │   ├── clusters.py           # Cluster-wise plots
│   │   ├── markers.py            # Marker gene analysis
│   │   ├── gene_analysis.py      # Global gene ranking
│   │   └── trajectories.py       # Trajectory plots
│   ├── export/
│   │   └── report.py             # Text report generation
│   └── workflow.py               # Main orchestration
│
├── modules/                       # Legacy framework (for reference)
├── experiments/configs/           # YAML configs (43 files)
├── configs/                       # YAML configs (4 files)
├── tests/                         # Unit tests
└── examples/                      # Example scripts

```

## ⚙️ Configuration

### YAML Format (experiments/configs/)
```yaml
data:
  data_path: "./data/..."
  cell_type_col: "cell_type"

ae:                               # Autoencoder
  hidden_dim: 32
  robust: true
  ae_pretrain_epochs: 10
  ae_epochs: 50

node:                             # Neural ODE
  model_type: "sde"               # or "ode"
  hidden_dim: 64
  latent_dim: 16
  epochs: 100

clustering:
  n_clusters: 8
  use_pca: true

sindy:
  degree: 3
  threshold: 0.05
```

### All 47 Configs Tested ✅
- 43 YAML configs in `experiments/configs/`
- 4 YAML configs in `configs/`
- Full feature parity across YAML configs

## 📊 Output Files

### Directory Structure
```
exp_030_node_sde_strong_20260506_201311_XXXXX/
├── plots/
│   ├── cluster_0_summary_panel.png
│   ├── cluster_0_ranked_genes_table.png
│   ├── cluster_0_top_trajectories.png (NEW)
│   ├── global_ranked_genes_by_variance.png (NEW)
│   ├── uncertainty_bands_top_genes.png (NEW)
│   ├── marker_cluster_summary.png (NEW)
│   ├── marker_trajectory_comparison.png (NEW)
│   ├── target_gene_rank_table.png (NEW)
│   ├── similar_genes_correlation_heatmap.png (NEW)
│   └── ... (60+ total PNG files)
│
├── summary.txt
├── metrics.json
├── top20_gene_ranks.txt (NEW)
├── sindy_equations.txt
├── sindy_cluster_0-7_equations.txt
├── sindy_cluster_equations.json
└── sindy_best_model.pkl
```

**Total: 67+ output files** (complete feature parity with Modules)

## 🔍 Error Handling

### Pattern (Correct Implementation)
- Non-critical failures logged as WARNING but pipeline continues
- No silent exception silencing (except-pass patterns)
- Critical errors (training, metrics) still raised normally

### Example
```python
try:
    visualize_marker_genes()
except Exception as e:
    logger.warning(f"Marker visualization failed: {e}")
    # Pipeline continues...
```

## ✅ Verification Checklist

- [x] All 47 config files compatible
- [x] 67+ output files generated
- [x] tqdm progress bars on long operations
- [x] Error handling does NOT silence errors
- [x] No except-pass patterns
- [x] Python syntax validated across all modules
- [x] Modules and Pipeline full feature parity

## 🛠️ Development

### Running Tests
```bash
pytest tests/ -v
```

### Running Specific Config
```bash
python unified_pipeline_runner.py --config ./experiments/configs/exp_001_baseline.yaml
```

### Debugging Mode
```python
import logging
logging.basicConfig(level=logging.DEBUG)
# Then run pipeline
```

## 📚 For Reference

- **[KEY_PAPERS_REFERENCE.md](./KEY_PAPERS_REFERENCE.md)** - Core research papers
- **[RESEARCH_FOUNDATION.md](./RESEARCH_FOUNDATION.md)** - Scientific background
- **[NEURAL_ODE_OT_vs_GLM_GAM_COMPARISON.md](./NEURAL_ODE_OT_vs_GLM_GAM_COMPARISON.md)** - Model comparison
- **[obsolete/](./obsolete/)** - Previous iteration documentation (for archival reference)

## 📝 Recent Updates (Latest Session)

**2026-05-06:**
- ✅ Added 16 new visualization functions across modular components
- ✅ Integrated tqdm progress bars on all long-running loops
- ✅ Verified error handling: no silent exception silencing
- ✅ Tested all 47 config files: 100% compatibility
- ✅ Generated complete pipeline→modules output parity
- ✅ Added text-based gene ranking export

## 🤝 Contributing

When modifying the pipeline:
1. Keep visualization functions modular (one responsibility per function)
2. Use tqdm for all loops > 10s expected duration
3. Use logger.warning() for non-critical errors, not except-pass
4. Test with at least 3 different config files
5. Verify output files in plots/ subdirectory

## 📞 Questions?

Refer to:
1. [PIPELINE_EXECUTION_GUIDE.md](./PIPELINE_EXECUTION_GUIDE.md) for how-to questions
2. [ARCHITECTURE.md](./ARCHITECTURE.md) for code structure questions
3. [RESEARCH_FOUNDATION.md](./RESEARCH_FOUNDATION.md) for scientific context
