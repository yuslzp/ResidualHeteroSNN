# Residual Heterogeneous SNN

This repository contains a compact PyTorch implementation for experiments that
combine two spiking neural-network ideas:

- SEW-style residual blocks with `ADD`, `AND`, or `IAND` spike-element-wise
  shortcuts.
- Homogeneous or heterogeneous LIF time constants, with optional trainable tau
  parameters.

The code supports Fashion-MNIST and Spiking Heidelberg Digits (SHD). The
Fashion-MNIST runs are useful for quick checks and static-image ablations. The
SHD depth runs are the main temporal benchmark and include model depths up to
16 in the public result script.

## Repository Layout

```text
residual_hetero/
  blocks.py                         # SHD residual/plain linear blocks
  neurons.py                        # reusable multi-step LIF modules
  models.py                         # Fashion-MNIST and SHD models
  shd_dataset.py                    # SHD HDF5 event-to-spike dataset
  train.py                          # shared single-run training entrypoint
  smoke_test.py                     # fast import/forward-pass check
  launch_fashion_mnist_8h_queue.py  # Fashion-MNIST result queue
  launch_shd_depth_queue.py         # SHD depth result queue
  gpu_slots.py                      # GPU slot locking for SHD queues
  scripts/
    fashion_mnist_8h_queue.sh
    shd_depth_queue.sh
  figures/                         # optional architecture figures
  analysis/fashion_mnist_shd/       # optional summarized result artifacts
```

## Setup

Run commands from the repository root, the directory that contains the
`residual_hetero/` package.

Create an environment with Python 3.10 or newer, then install the runtime
packages:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install torch torchvision numpy h5py wandb
```

Install the CUDA build of PyTorch that matches your machine if you plan to run
the full queues on GPU. See the official PyTorch install selector for the right
`pip install` command for your CUDA version.

Check that imports and forward passes work:

```bash
python -m compileall residual_hetero
python -m residual_hetero.smoke_test
```

## Datasets

Do not commit downloaded datasets to GitHub. The SHD HDF5 files are hundreds of
megabytes, and Fashion-MNIST is downloaded automatically by torchvision.

### Fashion-MNIST

Fashion-MNIST is downloaded by `torchvision.datasets.FashionMNIST` when
`--download` is passed:

```bash
python -m residual_hetero.train \
  --dataset fashion-mnist \
  --download \
  --epochs 1 \
  --max-train-batches 1 \
  --max-test-batches 1 \
  --wandb-mode disabled
```

By default the files are stored under `data/`. Use `--data-dir PATH` to choose a
different location.

### SHD

Download the Spiking Heidelberg Digits dataset from the Zenke Lab SHD page:

https://zenkelab.org/resources/spiking-heidelberg-datasets-shd/

The files used here are `shd_train.h5.gz` and `shd_test.h5.gz` from:

```text
https://zenkelab.org/datasets/
```

Decompress them after download:

```bash
gunzip shd_train.h5.gz
gunzip shd_test.h5.gz
```

Place the two HDF5 files where the training code expects them:

```text
residual_hetero/shd_train.h5
residual_hetero/shd_test.h5
```

Alternatively, keep them outside the repository and pass explicit paths:

```bash
python -m residual_hetero.train \
  --dataset shd \
  --shd-train-file /path/to/shd_train.h5 \
  --shd-test-file /path/to/shd_test.h5 \
  --epochs 1 \
  --max-train-batches 1 \
  --max-test-batches 1 \
  --wandb-mode disabled
```

## Single Runs

Fashion-MNIST example:

```bash
python -m residual_hetero.train \
  --dataset fashion-mnist \
  --download \
  --epochs 5 \
  --time-steps 4 \
  --input-encoding repeat \
  --use-heterogeneity \
  --no-use-residual \
  --wandb-mode disabled
```

SHD example:

```bash
python -m residual_hetero.train \
  --dataset shd \
  --epochs 100 \
  --time-steps 100 \
  --hidden-size 128 \
  --depth 8 \
  --use-residual \
  --use-heterogeneity \
  --train-tau \
  --wandb-mode online
```

Useful switches:

- `--use-residual` / `--no-use-residual`
- `--use-heterogeneity` / `--no-use-heterogeneity`
- `--train-tau` / `--no-train-tau`
- `--connect-f ADD|AND|IAND`
- `--input-encoding repeat|latency|poisson` for Fashion-MNIST
- `--depth N` for SHD

Each run writes `args.json`, checkpoints, and metrics under `--output-dir`.

## Result Scripts

The public repository should keep one Fashion-MNIST script and one SHD script as
examples of the reported experiments.

### Fashion-MNIST Result Queue

This launches the 64-run Fashion-MNIST ablation queue. It covers repeated,
latency, and Poisson encodings, the four residual/heterogeneity conditions, and
the tau sweep used in the Fashion-MNIST summary.

```bash
DRY_RUN=1 GPU_IDS=0,1,2,3 residual_hetero/scripts/fashion_mnist_8h_queue.sh
GPU_IDS=0,1,2,3 residual_hetero/scripts/fashion_mnist_8h_queue.sh
```

Use `DRY_RUN=1` first to inspect the exact commands. The script downloads
Fashion-MNIST by default. Set `DOWNLOAD=0` if the dataset is already present.

### SHD Depth Result Queue

This launches the SHD depth experiment. For the public up-to-depth-16 result,
pass `--depths 2,4,8,16` to the Python launcher:

```bash
python -m residual_hetero.launch_shd_depth_queue \
  --depths 2,4,8,16 \
  --gpu-ids 0,1,2,3 \
  --runs-per-gpu 2 \
  --wandb-mode online \
  --dry-run

python -m residual_hetero.launch_shd_depth_queue \
  --depths 2,4,8,16 \
  --gpu-ids 0,1,2,3 \
  --runs-per-gpu 2 \
  --wandb-mode online
```

The shell wrapper `residual_hetero/scripts/shd_depth_queue.sh` runs the same
launcher with its default depth list. Override paths and logging with
environment variables such as `GPU_IDS`, `RUNS_PER_GPU`, `OUTPUT_DIR`,
`WANDB_MODE`, `WANDB_PROJECT`, and `WANDB_GROUP`.

## Current Result Summary

The completed local summaries show different behavior on the two datasets:

- Fashion-MNIST: the best repeated-frame run was plain heterogeneous LIF at
  `0.9198` best test accuracy. Residual connections did not improve the compact
  Fashion-MNIST model.
- SHD depth: residual connections were important at larger depths, and
  residual plus heterogeneous tau gave the strongest completed depth-8 and
  depth-16 results in the local summary.

These summaries should be treated as experiment artifacts, not claims from the
code alone. Keep the CSV/PNG analysis artifacts only if you want the GitHub repo
to include reported numbers and plots.

## What To Upload To GitHub

Upload the files needed to run the code and reproduce the two public scripts:

```text
README.md
.gitignore
residual_hetero/__init__.py
residual_hetero/blocks.py
residual_hetero/neurons.py
residual_hetero/models.py
residual_hetero/shd_dataset.py
residual_hetero/train.py
residual_hetero/smoke_test.py
residual_hetero/gpu_slots.py
residual_hetero/launch_fashion_mnist_8h_queue.py
residual_hetero/launch_shd_depth_queue.py
residual_hetero/scripts/fashion_mnist_8h_queue.sh
residual_hetero/scripts/shd_depth_queue.sh
```

Optional but useful for a public project:

```text
residual_hetero/IMPLEMENTATION.md
residual_hetero/figures/
residual_hetero/analysis/fashion_mnist_shd/
may_09_8h_analysis.md
may_10_shd_results_analysis.md
```

Do not upload:

```text
residual_hetero/shd_train.h5
residual_hetero/shd_test.h5
data/
wandb/
residual_hetero/runs*/
__pycache__/
*.pth
*.pt
*.log
local environment files
presentation files or paper PDFs unless you have redistribution rights
```

The original source trees `neural_heterogeneity/` and
`Spike-Element-Wise-ResNet/` are not required to run this package.
