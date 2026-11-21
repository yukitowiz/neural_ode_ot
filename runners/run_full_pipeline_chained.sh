#!/bin/bash
# Monitors Plan A batch runner (Task 3354), then automatically launches modern_all (Tiers 1-3, 28 configs)

LOG_DIR="batch_logs"
mkdir -p "$LOG_DIR"
CHAIN_LOG="$LOG_DIR/chained_execution.log"

echo "[$(date)] [CHAIN-RUNNER] Monitoring existing batch runner..." | tee -a "$CHAIN_LOG"

while pgrep -f "runners/run_experiments_batch.py --phase all" > /dev/null; do
    sleep 60
done

echo "[$(date)] [CHAIN-RUNNER] Existing batch execution finished!" | tee -a "$CHAIN_LOG"
echo "[$(date)] [CHAIN-RUNNER] Starting modern_all batch suite (28 experiments)..." | tee -a "$CHAIN_LOG"

PYTHONPATH=. pixi run python runners/run_experiments_batch.py --phase modern_all >> "$CHAIN_LOG" 2>&1

echo "[$(date)] [CHAIN-RUNNER] All modern suites finished at $(date)!" | tee -a "$CHAIN_LOG"
