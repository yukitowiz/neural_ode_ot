#!/bin/bash
#$ -S /bin/bash
#$ -cwd
#$ -V
#$ -N neural_ode_ot
#$ -o /dev/null
#$ -e /dev/null
#$ -t 1-15
#$ -tc 10

export OMP_NUM_THREADS=20 MKL_NUM_THREADS=20 OPENBLAS_NUM_THREADS=20

set -euo pipefail

# Read config list from external file (one YAML path per line). Set CONFIG_LIST env var to override the default path.
CONFIG_LIST=${CONFIG_LIST:-configs/config_list.txt}
TARGET_NAME=${TARGET_NAME:-}

if [[ ! -f "$CONFIG_LIST" ]]; then
  echo "Config list not found: $CONFIG_LIST"
  exit 1
fi

# Load non-empty, non-comment lines into CONFIGS array
mapfile -t CONFIGS < <(grep -vE '^\s*(#|$)' "$CONFIG_LIST")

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
# mkdir -p "$out_dir"

log_file="logs/${JOB_NAME}.${JOB_ID}.${SGE_TASK_ID}.log"
exec > >(tee -a "$log_file") 2>&1

echo "[INFO] Running config: $cfg"
echo "[INFO] Output dir: $out_dir"

/home/tony/.pixi/bin/pixi run python runners/unified_pipeline_runner.py \
  --config "$cfg" \
  --out_dir "$out_dir" \
  --target_name "$TARGET_NAME"
