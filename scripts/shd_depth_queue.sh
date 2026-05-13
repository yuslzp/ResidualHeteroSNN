#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
cd "${REPO_ROOT}"

PYTHON_BIN="${PYTHON_BIN:-/projects/SNN/leo_workspace/miniconda3/envs/SeqSNN/bin/python}"
GPU_IDS="${GPU_IDS:-auto}"
RUNS_PER_GPU="${RUNS_PER_GPU:-2}"
# Shared with the other SHD launchers so concurrently started queues respect
# the same per-GPU slot budget.
GPU_SLOT_LOCK_DIR="${GPU_SLOT_LOCK_DIR:-/tmp/residual_hetero_gpu_slots}"
MIN_FREE_GPU_MEMORY_MB="${MIN_FREE_GPU_MEMORY_MB:-1024}"
OUTPUT_DIR="${OUTPUT_DIR:-residual_hetero/runs_shd_depth}"
WANDB_PROJECT="${WANDB_PROJECT:-residual-hetero-shd}"
WANDB_GROUP="${WANDB_GROUP:-shd-depth-headline}"
WANDB_MODE="${WANDB_MODE:-online}"
WANDB_SERVICE_WAIT="${WANDB_SERVICE_WAIT:-300}"
LAUNCH_STAGGER_SECONDS="${LAUNCH_STAGGER_SECONDS:-20}"

command=(
  "${PYTHON_BIN}" -m residual_hetero.launch_shd_depth_queue
  --python-bin "${PYTHON_BIN}"
  --gpu-ids "${GPU_IDS}"
  --runs-per-gpu "${RUNS_PER_GPU}"
  --gpu-slot-lock-dir "${GPU_SLOT_LOCK_DIR}"
  --min-free-gpu-memory-mb "${MIN_FREE_GPU_MEMORY_MB}"
  --output-dir "${OUTPUT_DIR}"
  --wandb-project "${WANDB_PROJECT}"
  --wandb-group "${WANDB_GROUP}"
  --wandb-mode "${WANDB_MODE}"
  --wandb-service-wait "${WANDB_SERVICE_WAIT}"
  --launch-stagger-seconds "${LAUNCH_STAGGER_SECONDS}"
)

if [[ "${DRY_RUN:-0}" == "1" || "${DRY_RUN:-0}" == "true" ]]; then
  # Print child commands and their planned GPU assignment without launching.
  command+=(--dry-run)
fi

echo "Launching 60-run SHD depth headline queue"
printf 'Command:'
printf ' %q' "${command[@]}"
printf '\n'

"${command[@]}"
