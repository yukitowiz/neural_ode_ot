# Pipeline Execution Guide

## How to Run the Unified Pipeline

This guide covers all execution scenarios for the Neural ODE-OT pipeline.

## 📋 Prerequisites

```bash
# Install environment
pixi install

# Verify installation
python -c "import torch; import numpy as np; print('OK')"
```

## 🚀 Basic Execution

### Run with Default Config
```bash
python unified_pipeline_runner.py \
  --config ./experiments/configs/exp_030_node_sde_strong.yaml
```

**Output Directory:** Automatically created as `exp_030_node_sde_strong_YYYYMMDD_HHMMSS_PID/`

### Run with Custom Output Directory
```bash
python unified_pipeline_runner.py \
  --config ./experiments/configs/exp_030_node_sde_strong.yaml \
  --out_dir ./my_results
```

**Output Directory:** `my_results/exp_030_node_sde_strong_YYYYMMDD_HHMMSS_PID/`

## 📦 Configuration Files

### Using YAML Format (Experiments)
```bash
# List available YAML configs
ls -la experiments/configs/

# Run specific experiment
python unified_pipeline_runner.py \
  --config ./experiments/configs/exp_001_baseline.yaml

python unified_pipeline_runner.py \
  --config ./experiments/configs/exp_030_node_sde_strong.yaml

python unified_pipeline_runner.py \
  --config ./experiments/configs/exp_003_thresh_0.05.yaml
```

### Using YAML Format (Pipeline Configs)
```bash
# List available YAML configs
ls -la configs/

# Run config
python unified_pipeline_runner.py \
  --config ./configs/tier4_viz.yaml

python unified_pipeline_runner.py \
  --config ./configs/merged.yaml
```

### Config Compatibility
✅ **All 47 configs tested and working:**
- 43 YAML configs: `experiments/configs/exp_*.yaml`
- 4 YAML configs: `configs/*.yaml`

## ⏱️ Expected Runtime

| Phase | Duration | Progress Indicator |
|-------|----------|-------------------|
| Data Loading | 15-30s | `[0/221]` counter |
| Autoencoder Training | 5-10 min | `Autoencoder Fine-tuning: ▓▓▓` |
| NODE/SDE Training | 5-10 min | `Training ODE/SDE: ▓▓▓` |
| Kinematic Analysis | 1-3 min | `Generating Cluster Summaries: ▓▓▓` |
| SINDy Analysis | 2-5 min | `Running SINDy per Cluster: ▓▓▓` |
| Visualization | 2-5 min | (no tqdm) |
| **Total** | **15-35 min** | - |

## 📊 Expected Output

### Console Log
```
[2026-05-06 HH:MM:SS] [INFO] Loading data [0/221]
[2026-05-06 HH:MM:SS] [INFO] Training autoencoder (robust)
Autoencoder Fine-tuning:   0%|          | 0/100 [00:00<?, ?it/s]
Autoencoder Fine-tuning:  42%|████▏     | 42/100 [00:33<00:47, 1.22s/it]
Autoencoder Fine-tuning: 100%|██████████| 100/100 [01:23<00:00, 0.84s/it]
[2026-05-06 HH:MM:SS] [INFO] Building OT trajectory
[2026-05-06 HH:MM:SS] [INFO] Training SDE
Training SDE:   0%|          | 0/100 [00:00<?, ?it/s]
Training SDE:  78%|███████▊  | 78/100 [02:08<00:35, 1.59s/it]
Training SDE: 100%|██████████| 100/100 [02:45<00:00, 1.65s/it]
[2026-05-06 HH:MM:SS] [INFO] Running MC-Dropout inference (n=30)
[2026-05-06 HH:MM:SS] [INFO] Decoding to expression space
[2026-05-06 HH:MM:SS] [INFO] Evaluating metrics
[2026-05-06 HH:MM:SS] [INFO] EMD: 0.361297 | Smoothness: 5.062911 | Continuity: 9.999046e-01
[2026-05-06 HH:MM:SS] [INFO] Generating gene rankings
[2026-05-06 HH:MM:SS] [INFO] Performing kinematic analysis and clustering
Generating Cluster Summaries:   0%|          | 0/8 [00:00<?, ?it/s]
Generating Cluster Summaries:  50%|█████     | 4/8 [00:05<00:05, 1.45s/it]
Generating Cluster Summaries: 100%|██████████| 8/8 [00:11<00:00, 1.45s/it]
[2026-05-06 HH:MM:SS] [INFO] Running cluster-wise SINDy analysis
Running SINDy per Cluster:   0%|          | 0/8 [00:00<?, ?it/s]
Running SINDy per Cluster:  75%|███████▌  | 6/8 [00:12<00:04, 2.15s/it]
Running SINDy per Cluster: 100%|██████████| 8/8 [00:16<00:00, 2.15s/it]
[2026-05-06 HH:MM:SS] [INFO] Generating general visualizations
[2026-05-06 HH:MM:SS] [INFO] All done.
```

### Output Directory Structure
```
exp_030_node_sde_strong_20260506_201311_XXXXX/
├── plots/                          # 60+ visualization PNG files
│   ├── cluster_0_summary_panel.png
│   ├── cluster_0_ranked_genes_table.png
│   ├── cluster_0_representative_trajectories.png
│   ├── cluster_0_top_trajectories.png
│   ├── cluster_1_summary_panel.png
│   ├── ...
│   ├── global_ranked_genes_by_variance.png
│   ├── uncertainty_bands_top_genes.png
│   ├── gene_rank_top20.png
│   ├── marker_cluster_summary.png
│   ├── marker_trajectory_comparison.png
│   ├── target_gene_rank_table.png
│   ├── similar_genes_correlation_heatmap.png
│   ├── kinematic_umap_pos.png
│   ├── kinematic_umap_full.png
│   └── ... (60+ total)
│
├── summary.txt                     # One-line metrics summary
├── metrics.json                    # Detailed metrics (EMD, Smoothness, etc.)
├── evaluation_summary.txt          # Detailed evaluation metrics
├── top20_gene_ranks.txt            # Top 20 gene ranking (text)
│
├── kinematic_umap_ablation_summary.csv
│
├── sindy_equations.txt             # Global SINDy equations
├── sindy_cluster_0_equations.txt   # Per-cluster equations (8 files total)
├── sindy_cluster_1_equations.txt
├── ...
├── sindy_cluster_equations.json    # Structured equation data
└── sindy_best_model.pkl            # Serialized model (if available)
```

### 🌐 Web UI Inspection (MLflow Dashboard)
When MLflow logging is enabled (`mlflow.enabled: true`), all parameters, metrics (`smoothness`, `emd`, `local_continuity`), and high-resolution plots (`training_loss_curves.png`, `trajectory_dynamics_quality.png`, `kinematic_score_genes_*.png`) are automatically synced.

Launch the interactive Web UI dashboard:
```bash
# Local / SSH port-forwarding:
pixi run mlflow ui --port 5000

# Direct remote access (bind to 0.0.0.0):
pixi run mlflow ui --port 5000 --host 0.0.0.0 --allowed-hosts "*" --cors-allowed-origins "*"
```
Open **`http://localhost:5000`** (or `http://<server-ip>:5000`) in your browser. For detailed navigation, metric interpretation, and multi-run comparison techniques, refer to **[`docs/MLFLOW_GUIDE.md`](./docs/MLFLOW_GUIDE.md)**.


## 🔧 Troubleshooting

### Issue: "Module not found: pipeline"
```bash
# Solution: Run from repository root
cd /path/to/neural_ode_ot
python unified_pipeline_runner.py --config ./experiments/configs/exp_030_node_sde_strong.yaml
```

### Issue: "Config file not found"
```bash
# Solution: Use absolute or relative paths
python unified_pipeline_runner.py --config $(pwd)/experiments/configs/exp_030_node_sde_strong.yaml
```

### Issue: "CUDA out of memory"
```bash
# Solution 1: Reduce batch size in config
# Edit ./experiments/configs/exp_030_node_sde_strong.yaml:
#   ae:
#     batch_size: 32  # reduce from 64

# Solution 2: Use CPU
export CUDA_VISIBLE_DEVICES=""
python unified_pipeline_runner.py --config ./experiments/configs/exp_030_node_sde_strong.yaml
```

### Issue: No progress bars visible
```bash
# This is normal in non-interactive environments (e.g., batch jobs)
# tqdm still works correctly, just outputs progress as lines instead of dynamic bars
# Check process is running: ps aux | grep unified_pipeline
```

### Issue: "Warning: Cluster visualization failed"
```bash
# Non-critical error (specific to large datasets)
# Pipeline continues normally
# Check output/plots/ for generated visualizations
```

## 📝 Notes for Supercomputer Execution

### SLURM Job Script Example
```bash
#!/bin/bash
#SBATCH --job-name=neural_ode_ot
#SBATCH --time=01:00:00
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --gpus=1
#SBATCH --mem=64G

cd /path/to/neural_ode_ot
module load cuda/11.8 gcc/9.3

python unified_pipeline_runner.py \
  --config ./experiments/configs/exp_030_node_sde_strong.yaml \
  --out_dir /work/results
```

### Monitoring
```bash
# Watch directory for output
watch -n 5 "ls -lh /work/results/exp_030* | tail -10"

# Check process
ps aux | grep unified_pipeline

# Tail log (if output is captured)
tail -f output.log
```

## ✅ Verification Steps

After execution, verify output:

```bash
# Check directory structure
ls -la exp_030_node_sde_strong_20260506_201311_XXXXX/plots/ | wc -l
# Should show 60+ PNG files

# Check metrics
cat exp_030_node_sde_strong_20260506_201311_XXXXX/metrics.json

# Check gene rankings
head -20 exp_030_node_sde_strong_20260506_201311_XXXXX/top20_gene_ranks.txt

# Check SINDy equations
cat exp_030_node_sde_strong_20260506_201311_XXXXX/sindy_equations.txt
```

## 🔄 Batch Processing Multiple Configs

```bash
#!/bin/bash
# Process multiple experiments

for config in experiments/configs/exp_{001,003,010,030}*.yaml; do
  echo "Processing $config..."
  python unified_pipeline_runner.py --config "$config" --out_dir ./results
  echo "Done: $config"
done

echo "All experiments completed!"
```

## 🚫 Common Mistakes

| Mistake | Solution |
|---------|----------|
| Running from wrong directory | Always run from repo root: `cd neural_ode_ot` |
| Wrong config path | Use `./experiments/configs/` for YAML |
| No output directory permissions | Ensure write access to `--out_dir` |
| Old tqdm not visible | This is normal on HPC; pipeline is still running |
| Ignoring warnings | Warnings are logged; pipeline continues (by design) |

## 📞 Getting Help

1. **Check console output** - Look for `[ERROR]` or `[WARNING]` messages
2. **Verify config file exists** - `ls -l ./experiments/configs/exp_030_node_sde_strong.yaml`
3. **Check disk space** - `df -h` (need ~10GB for full output)
4. **Review metrics.json** - Check if computation completed successfully
5. **Compare with previous_results/** - Verify output structure matches expected format
