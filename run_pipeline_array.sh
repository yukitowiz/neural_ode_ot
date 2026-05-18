#!/bin/bash
#$ -S /bin/bash
#$ -cwd
#$ -V
#$ -N neural_ode_ot
#$ -o /dev/null
#$ -e /dev/null
#$ -t 1-40
#$ -tc 10

export OMP_NUM_THREADS=20 MKL_NUM_THREADS=20 OPENBLAS_NUM_THREADS=20

set -euo pipefail

readonly CONFIGS=(
  "experiments/configs/exp_001_baseline.yaml"
  "experiments/configs/exp_002_sindy_smoothed_diff.yaml"
  "experiments/configs/exp_003_thresh_0.02.yaml"
  "experiments/configs/exp_003_thresh_0.05.yaml"
  "experiments/configs/exp_003_thresh_0.1.yaml"
  "experiments/configs/exp_003_thresh_0.2.yaml"
  "experiments/configs/exp_004_sindy_smoothed_thresh_0_05.yaml"
  "experiments/configs/exp_005_finite_thresh_0_05.yaml"
  "experiments/configs/exp_006_spline_thresh_0_05.yaml"
  "experiments/configs/exp_007_degree1_smoothed_thresh_0_05.yaml"
  "experiments/configs/exp_008_smooth_thresh_0_05_alpha_0_01.yaml"
  "experiments/configs/exp_009_smooth_thresh_0_05_alpha_0_05.yaml"
  "experiments/configs/exp_010_smooth_thresh_0_05_alpha_0_1.yaml"
  "experiments/configs/exp_011_degree1_finite_thresh_0_05.yaml"
  "experiments/configs/exp_012_smooth_thresh_0_05_alpha_0_05_forward.yaml"
  "experiments/configs/exp_013_smooth_thresh_0_05_alpha_0_1_forward.yaml"
  "experiments/configs/exp_014_degree1_finite_thresh_0_05_forward.yaml"
  "experiments/configs/exp_015_node_covloss_0_1.yaml"
  "experiments/configs/exp_016_node_covloss_0_5.yaml"
  "experiments/configs/exp_017_ot_eps_0_05.yaml"
  "experiments/configs/exp_018_ot_eps_0_5.yaml"
  "experiments/configs/exp_019_node_mmd_0_1.yaml"
  "experiments/configs/exp_020_node_mmd_0_5.yaml"
  "experiments/configs/exp_021_node_swd_0_1.yaml"
  "experiments/configs/exp_022_node_swd_0_5.yaml"
  "experiments/configs/exp_023_node_swd_0_1.yaml"
  "experiments/configs/exp_024_node_swd_0_5.yaml"
  "experiments/configs/exp_025_unbalanced_ot_eps_0_05.yaml"
  "experiments/configs/exp_026_unbalanced_ot_eps_0_05_regm_2.yaml"
  "experiments/configs/exp_027_trapping_sindy_degree1.yaml"
  "experiments/configs/exp_028_trapping_sindy_degree2.yaml"
  "experiments/configs/exp_029_node_sde.yaml"
  "experiments/configs/exp_030_node_sde_strong.yaml"
  "experiments/configs/exp_thresh_0.01.yaml"
  "experiments/configs/exp_thresh_0.02.yaml"
  "experiments/configs/exp_thresh_0.05.yaml"
  "experiments/configs/exp_thresh_0.1.yaml"
  "experiments/configs/exp_thresh_0.2.yaml"
  "experiments/configs/phase2_ot_gene_filter.yaml"
  "experiments/configs/phase3_advanced_visualization.yaml"
)

mkdir -p logs results

task_index=$((SGE_TASK_ID - 1))
if (( task_index < 0 || task_index >= ${#CONFIGS[@]} )); then
  echo "Invalid SGE_TASK_ID=${SGE_TASK_ID}; expected 1..${#CONFIGS[@]}"
  exit 1
fi

cfg="${CONFIGS[$task_index]}"
if [[ ! -f "$cfg" ]]; then
  echo "Config not found: $cfg"
  exit 1
fi

base=$(basename "$cfg")
base=${base%.yaml}
base=${base%.json}

out_dir="results/${base}_${JOB_ID}_${SGE_TASK_ID}"
mkdir -p "$out_dir"

log_file="logs/${JOB_NAME}.${JOB_ID}.${SGE_TASK_ID}.log"
exec > >(tee -a "$log_file") 2>&1

echo "[INFO] Running config: $cfg"
echo "[INFO] Output dir: $out_dir"

/home/tony/.pixi/bin/pixi run python unified_pipeline_runner.py \
  --config "$cfg" \
  --out_dir "$out_dir"
