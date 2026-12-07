#!/bin/bash
# wait_and_run.sh THRESHOLD_MIB LOGFILE CMD...
# Polls nvidia-smi; when no single compute app uses > THRESHOLD MiB (i.e. no other
# team occupying), grabs flock -x on the GPU lock and runs CMD. Logs to LOGFILE.
THRESH=${1:?}; LOG=${2:?}; shift 2
export PATH=/home/luofan/.venv/bin:$PATH
export TORCH_CUDA_ARCH_LIST=12.1a
echo "[wait] polling for clean GPU (threshold ${THRESH} MiB)..." >> "$LOG"
while true; do
  MAX=$(nvidia-smi --query-compute-apps=used_memory --format=csv,noheader,nounits 2>/dev/null | sort -n | tail -1)
  MAX=${MAX:-0}
  if [ "$MAX" -lt "$THRESH" ]; then
    echo "[wait] clean window (max proc ${MAX} MiB) at $(date). Acquiring lock + running." >> "$LOG"
    flock -x /home/luofan/gpu.lock bash -c "nvidia-smi --query-gpu=clocks.sm --format=csv,noheader >> \"$LOG\" 2>&1; $* >> \"$LOG\" 2>&1"
    echo "[wait] command finished at $(date)." >> "$LOG"
    break
  fi
  sleep 30
done
