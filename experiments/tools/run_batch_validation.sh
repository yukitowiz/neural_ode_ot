#!/bin/bash
# Batch validation runner - one-command execution

# Configuration
BASELINE="exp_001_baseline_20260419_004858_146779"
OUTPUT_DIR="experiments/analysis/batch_validation"

# Find all experiments (adjust pattern as needed)
# Option 1: All experiments
# PATTERN="experiments/runs/exp_*"

# Option 2: Specific numbered range
PATTERN="experiments/runs/exp_0[0-9]_*"

# Option 3: Specific experiments only
# PATTERN="experiments/runs/exp_027_* experiments/runs/exp_028_* experiments/runs/exp_029_*"

# Run batch validation with mean_improvement metric
python experiments/tools/batch_marker_validation.py --experiments $PATTERN --baseline-name $BASELINE --output-dir $OUTPUT_DIR --metric mean_improvement

echo ""
echo "Results saved to: $OUTPUT_DIR"
echo "Main outputs:"
echo "  - experiment_rankings.csv"
echo "  - experiment_rankings.json"
