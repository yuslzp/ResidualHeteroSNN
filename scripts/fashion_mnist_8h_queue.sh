#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
cd "${REPO_ROOT}"

PYTHON_BIN="${PYTHON_BIN:-/projects/SNN/leo_workspace/miniconda3/envs/SeqSNN/bin/python}"
# This legacy Fashion-MNIST queue uses one process per listed GPU and does not
# participate in the shared SHD GPU slot locks.
GPU_IDS="${GPU_IDS:-0,1,2,3}"
OUTPUT_DIR="${OUTPUT_DIR:-residual_hetero/runs_fashion_mnist_8h}"
WANDB_PROJECT="${WANDB_PROJECT:-residual-hetero-fashion-mnist}"
WANDB_GROUP="${WANDB_GROUP:-fashion-mnist-8h-debug}"
WANDB_SERVICE_WAIT="${WANDB_SERVICE_WAIT:-300}"
LAUNCH_STAGGER_SECONDS="${LAUNCH_STAGGER_SECONDS:-20}"

command=(
  "${PYTHON_BIN}" -m residual_hetero.launch_fashion_mnist_8h_queue
  --python-bin "${PYTHON_BIN}"
  --gpu-ids "${GPU_IDS}"
  --output-dir "${OUTPUT_DIR}"
  --wandb-project "${WANDB_PROJECT}"
  --wandb-group "${WANDB_GROUP}"
  --wandb-service-wait "${WANDB_SERVICE_WAIT}"
  --launch-stagger-seconds "${LAUNCH_STAGGER_SECONDS}"
)

if [[ "${DRY_RUN:-0}" == "1" || "${DRY_RUN:-0}" == "true" ]]; then
  # Print child commands and their round-robin GPU assignment without launching.
  command+=(--dry-run)
fi

if [[ "${DOWNLOAD:-1}" == "0" || "${DOWNLOAD:-1}" == "false" ]]; then
  command+=(--no-download)
fi

echo "Launching 64-run Fashion-MNIST debug queue"
printf 'Command:'
printf ' %q' "${command[@]}"
printf '\n'

"${command[@]}"
