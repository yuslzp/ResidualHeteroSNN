"""Train residual/heterogeneous SNNs on Fashion-MNIST or SHD.

The training entrypoint is intentionally shared by one-off runs and queue
launchers. CLI arguments are persisted to ``args.json`` before training so a
launcher log plus the run directory is enough to reproduce a child process.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import subprocess
from pathlib import Path
from typing import Iterable

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import datasets, transforms

from .models import ResidualHeteroSNN, SHDResidualHeteroSNN
from .shd_dataset import SHDSpikeDataset


class EncodedFrameDataset(Dataset):
    """Encode static Fashion-MNIST images as multi-step spike/frame inputs."""

    def __init__(self, base_dataset: Dataset, time_steps: int, input_encoding: str) -> None:
        if time_steps < 1:
            raise ValueError("time_steps must be positive")
        if input_encoding not in {"repeat", "latency", "poisson"}:
            raise ValueError(f"Unsupported input encoding: {input_encoding}")
        self.base_dataset = base_dataset
        self.time_steps = time_steps
        self.input_encoding = input_encoding

    def __len__(self) -> int:
        return len(self.base_dataset)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        image, label = self.base_dataset[index]
        if self.input_encoding == "repeat":
            frames = image.unsqueeze(0).repeat(self.time_steps, 1, 1, 1)
        elif self.input_encoding == "latency":
            frames = self._latency_encode(image)
        elif self.input_encoding == "poisson":
            frames = torch.bernoulli(image.unsqueeze(0).expand(self.time_steps, -1, -1, -1))
        else:
            raise RuntimeError(f"Unhandled input encoding: {self.input_encoding}")
        return frames, int(label)

    def _latency_encode(self, image: torch.Tensor) -> torch.Tensor:
        frames = torch.zeros((self.time_steps, *image.shape), dtype=image.dtype)
        flat_image = image.flatten()
        active_pixels = flat_image > 0.0
        if not active_pixels.any():
            return frames

        spike_times = torch.round((1.0 - flat_image) * (self.time_steps - 1)).long()
        pixel_indices = torch.arange(flat_image.numel())
        frames.view(self.time_steps, -1)[
            spike_times[active_pixels],
            pixel_indices[active_pixels],
        ] = 1.0
        return frames


def parse_args() -> argparse.Namespace:
    """Parse CLI flags without applying dataset-specific defaults."""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=["fashion-mnist", "shd"], default="fashion-mnist")
    parser.add_argument("--data-dir", default="data", help="Fashion-MNIST root directory")
    parser.add_argument("--download", action="store_true", help="Download Fashion-MNIST if missing")
    parser.add_argument("--shd-train-file", default="residual_hetero/shd_train.h5")
    parser.add_argument("--shd-test-file", default="residual_hetero/shd_test.h5")
    parser.add_argument("--shd-duration-seconds", type=float, default=1.0)
    parser.add_argument("--shd-train-time-scale-mode", choices=["fixed", "lognormal"], default="fixed")
    parser.add_argument("--shd-train-time-scale", type=float, default=1.0)
    parser.add_argument("--shd-test-time-scale", type=float, default=1.0)
    parser.add_argument("--shd-time-scale-lognormal-mu", type=float, default=0.0)
    parser.add_argument("--shd-time-scale-lognormal-sigma", type=float, default=0.5)
    parser.add_argument("--shd-time-scale-min", type=float, default=0.25)
    parser.add_argument("--shd-time-scale-max", type=float, default=4.0)
    parser.add_argument(
        "--shd-eval-time-scales",
        default="",
        help="Comma-separated fixed SHD time scales for extra evaluation, e.g. 0.25,0.5,1,2,4",
    )
    parser.add_argument(
        "--eval-extra-every-epochs",
        type=int,
        default=0,
        help="Evaluate extra SHD time scales every N epochs; 0 means final epoch only",
    )
    parser.add_argument("--shd-noise-rate-hz", type=float, default=1.2)
    parser.add_argument("--shd-delete-prob", type=float, default=0.001)
    parser.add_argument("--output-dir", default="residual_hetero/runs", help="Directory for checkpoints and args")
    parser.add_argument("--run-name", default=None, help="Run name; defaults to feature flags")

    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--tau-lr", type=float, default=None, help="Learning rate for trainable tau parameters")
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--beta1", type=float, default=0.9)
    parser.add_argument("--beta2", type=float, default=0.999)
    parser.add_argument("--use-scheduler", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--warmup-epochs", type=int, default=5)
    parser.add_argument("--seed", type=int, default=2020)
    parser.add_argument("--device", default="auto", help="'auto', 'cpu', or a torch device string")
    parser.add_argument("--amp", action="store_true", help="Use CUDA automatic mixed precision")
    parser.add_argument("--deterministic", action=argparse.BooleanOptionalAction, default=True)

    parser.add_argument("--time-steps", type=int, default=None)
    parser.add_argument("--input-encoding", choices=["repeat", "latency", "poisson"], default="repeat")
    parser.add_argument("--width", type=int, default=16)
    parser.add_argument("--hidden-size", type=int, default=128)
    parser.add_argument("--depth", type=int, default=2)
    parser.add_argument("--input-size", type=int, default=700)
    parser.add_argument("--use-residual", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--use-heterogeneity", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--train-tau", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--connect-f", choices=["ADD", "AND", "IAND"], default="ADD")
    parser.add_argument("--tau-mean", type=float, default=2.0)
    parser.add_argument("--tau-m-init", type=float, default=20.0)
    parser.add_argument("--tau-s-init", type=float, default=10.0)
    parser.add_argument("--tau-distribution", choices=["constant", "gamma", "normal", "uniform"], default="gamma")
    parser.add_argument("--tau-distribution-param", type=float, default=3.0)
    parser.add_argument("--tau-min", type=float, default=None)
    parser.add_argument("--tau-max", type=float, default=None)
    parser.add_argument("--dt", type=float, default=1.0)
    parser.add_argument("--surrogate-alpha", type=float, default=2.0)

    parser.add_argument("--max-train-batches", type=int, default=None)
    parser.add_argument("--max-test-batches", type=int, default=None)
    parser.add_argument("--wandb-mode", choices=["offline", "online", "disabled"], default="offline")
    parser.add_argument("--wandb-project", default="residual-hetero")
    parser.add_argument("--wandb-group", default=None)
    parser.add_argument("--wandb-dir", default=None)
    parser.add_argument("--wandb-service-wait", type=int, default=300)

    return parser.parse_args()


def apply_dataset_defaults(args: argparse.Namespace) -> None:
    """Fill defaults that differ between static Fashion-MNIST and SHD runs."""

    # Keep these defaults here instead of in argparse so launchers can omit
    # dataset-dependent values while still recording the resolved values.
    if args.dataset == "shd":
        if args.epochs is None:
            args.epochs = 100
        if args.batch_size is None:
            args.batch_size = 128
        if args.time_steps is None:
            args.time_steps = 100
        if args.train_tau is None:
            args.train_tau = True
        if args.tau_min is None:
            args.tau_min = 3.0 * args.dt
        if args.tau_max is None:
            args.tau_max = 100.0
        if args.use_scheduler is None:
            args.use_scheduler = True
    else:
        if args.epochs is None:
            args.epochs = 5
        if args.batch_size is None:
            args.batch_size = 64
        if args.time_steps is None:
            args.time_steps = 4
        if args.train_tau is None:
            args.train_tau = False
        if args.tau_min is None:
            args.tau_min = 1.01
        if args.use_scheduler is None:
            args.use_scheduler = False


def set_seed(seed: int, deterministic: bool) -> None:
    """Seed Python, NumPy, PyTorch, and DataLoader workers consistently."""

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = deterministic
    torch.backends.cudnn.benchmark = not deterministic
    torch.use_deterministic_algorithms(deterministic, warn_only=True)


def seed_worker(worker_id: int) -> None:
    worker_seed = torch.initial_seed() % 2**32
    random.seed(worker_seed)
    np.random.seed(worker_seed)


def get_git_commit() -> str | None:
    """Return the current git commit when training is launched inside a repo."""

    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return None
    return result.stdout.strip() or None


def parse_float_list(value: str) -> list[float]:
    """Parse comma-separated float CLI values, accepting an empty string."""

    if not value.strip():
        return []
    values = []
    for item in value.split(","):
        item = item.strip()
        if not item:
            continue
        values.append(float(item))
    return values


def resolve_device(device_name: str) -> torch.device:
    if device_name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_name)


def make_run_name(args: argparse.Namespace) -> str:
    """Build a stable fallback run name from the main experimental switches."""

    if args.run_name:
        return args.run_name
    residual = "residual" if args.use_residual else "plain"
    hetero = "hetero" if args.use_heterogeneity else "homogeneous"
    tau = "train_tau" if args.train_tau else "fixed_tau"
    if args.dataset == "shd":
        return (
            f"shd_d{args.depth}_{residual}_{hetero}_{tau}_"
            f"T{args.time_steps}_h{args.hidden_size}"
        )
    return f"{residual}_{hetero}_{tau}_T{args.time_steps}_w{args.width}"


def make_fashion_mnist_loaders(args: argparse.Namespace) -> tuple[DataLoader, DataLoader]:
    """Create deterministic Fashion-MNIST loaders with temporal encodings."""

    transform = transforms.ToTensor()
    train_base = datasets.FashionMNIST(
        root=args.data_dir,
        train=True,
        transform=transform,
        download=args.download,
    )
    test_base = datasets.FashionMNIST(
        root=args.data_dir,
        train=False,
        transform=transform,
        download=args.download,
    )
    train_set = EncodedFrameDataset(train_base, args.time_steps, args.input_encoding)
    test_set = EncodedFrameDataset(test_base, args.time_steps, args.input_encoding)
    generator = torch.Generator()
    generator.manual_seed(args.seed)

    train_loader = DataLoader(
        train_set,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.workers,
        pin_memory=torch.cuda.is_available(),
        drop_last=True,
        worker_init_fn=seed_worker,
        generator=generator,
    )
    test_loader = DataLoader(
        test_set,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.workers,
        pin_memory=torch.cuda.is_available(),
        worker_init_fn=seed_worker,
    )
    return train_loader, test_loader


def make_shd_loaders(args: argparse.Namespace) -> tuple[DataLoader, DataLoader]:
    """Create SHD loaders, applying augmentation only to the training split."""

    train_set = SHDSpikeDataset(
        args.shd_train_file,
        time_steps=args.time_steps,
        num_units=args.input_size,
        duration_seconds=args.shd_duration_seconds,
        time_scale=args.shd_train_time_scale,
        time_scale_mode=args.shd_train_time_scale_mode,
        time_scale_lognormal_mu=args.shd_time_scale_lognormal_mu,
        time_scale_lognormal_sigma=args.shd_time_scale_lognormal_sigma,
        time_scale_min=args.shd_time_scale_min,
        time_scale_max=args.shd_time_scale_max,
        noise_rate_hz=args.shd_noise_rate_hz,
        delete_prob=args.shd_delete_prob,
        training=True,
    )
    test_set = SHDSpikeDataset(
        args.shd_test_file,
        time_steps=args.time_steps,
        num_units=args.input_size,
        duration_seconds=args.shd_duration_seconds,
        time_scale=args.shd_test_time_scale,
        training=False,
    )
    generator = torch.Generator()
    generator.manual_seed(args.seed)

    train_loader = DataLoader(
        train_set,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.workers,
        pin_memory=torch.cuda.is_available(),
        drop_last=True,
        worker_init_fn=seed_worker,
        generator=generator,
    )
    test_loader = DataLoader(
        test_set,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.workers,
        pin_memory=torch.cuda.is_available(),
        worker_init_fn=seed_worker,
    )
    return train_loader, test_loader


def make_data_loaders(args: argparse.Namespace) -> tuple[DataLoader, DataLoader]:
    if args.dataset == "fashion-mnist":
        return make_fashion_mnist_loaders(args)
    if args.dataset == "shd":
        return make_shd_loaders(args)
    raise ValueError(f"Unsupported dataset: {args.dataset}")


def make_shd_eval_loader(args: argparse.Namespace, time_scale: float) -> DataLoader:
    """Create an SHD test loader for one fixed time-scale robustness probe."""

    test_set = SHDSpikeDataset(
        args.shd_test_file,
        time_steps=args.time_steps,
        num_units=args.input_size,
        duration_seconds=args.shd_duration_seconds,
        time_scale=time_scale,
        training=False,
    )
    return DataLoader(
        test_set,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.workers,
        pin_memory=torch.cuda.is_available(),
        worker_init_fn=seed_worker,
    )


def limited_batches(loader: Iterable, max_batches: int | None) -> Iterable:
    """Yield at most ``max_batches`` batches for smoke tests and tiny runs."""

    for batch_index, batch in enumerate(loader):
        if max_batches is not None and batch_index >= max_batches:
            break
        yield batch


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    max_batches: int | None,
    scaler: torch.cuda.amp.GradScaler | None,
    tau_min: float,
    tau_max: float | None,
) -> tuple[float, float]:
    """Run one training epoch and keep trainable tau values within bounds."""

    model.train()
    total_loss = 0.0
    total_correct = 0
    total_samples = 0

    for frames, labels in limited_batches(loader, max_batches):
        frames = frames.to(device)
        labels = labels.to(device)
        optimizer.zero_grad(set_to_none=True)

        if scaler is not None:
            with torch.cuda.amp.autocast():
                logits = model(frames)
                loss = F.cross_entropy(logits, labels)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            logits = model(frames)
            loss = F.cross_entropy(logits, labels)
            loss.backward()
            optimizer.step()
        if hasattr(model, "clamp_tau_"):
            model.clamp_tau_(tau_min, tau_max)

        batch_size = labels.numel()
        total_samples += batch_size
        total_loss += loss.item() * batch_size
        total_correct += (logits.argmax(dim=1) == labels).sum().item()

    if total_samples == 0:
        raise RuntimeError("No training samples were processed")
    return total_loss / total_samples, total_correct / total_samples


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    max_batches: int | None,
) -> tuple[float, float]:
    model.eval()
    total_loss = 0.0
    total_correct = 0
    total_samples = 0

    for frames, labels in limited_batches(loader, max_batches):
        frames = frames.to(device)
        labels = labels.to(device)
        logits = model(frames)
        loss = F.cross_entropy(logits, labels)

        batch_size = labels.numel()
        total_samples += batch_size
        total_loss += loss.item() * batch_size
        total_correct += (logits.argmax(dim=1) == labels).sum().item()

    if total_samples == 0:
        raise RuntimeError("No test samples were processed")
    return total_loss / total_samples, total_correct / total_samples


def format_time_scale_key(time_scale: float) -> str:
    key = f"{time_scale:g}".replace("-", "m").replace(".", "p")
    return key


def evaluate_time_scale_sweep(
    model: nn.Module,
    loaders: dict[float, DataLoader],
    device: torch.device,
    max_batches: int | None,
) -> dict[str, float]:
    """Evaluate SHD robustness metrics across fixed test-time time scales."""

    metrics = {}
    accuracies = []

    for time_scale in sorted(loaders):
        loss, accuracy = evaluate(model, loaders[time_scale], device, max_batches)
        key = format_time_scale_key(time_scale)
        metrics[f"test/time_scale_{key}/loss"] = loss
        metrics[f"test/time_scale_{key}/accuracy"] = accuracy
        accuracies.append((time_scale, accuracy))

    if not accuracies:
        return metrics

    scales = np.array([item[0] for item in accuracies], dtype=np.float64)
    values = np.array([item[1] for item in accuracies], dtype=np.float64)
    metrics["test/time_scale_worst_accuracy"] = float(values.min())
    metrics["test/time_scale_best_accuracy"] = float(values.max())
    metrics["test/time_scale_range"] = float(values.max() - values.min())
    edge_worst = min(values[0], values[-1])
    metrics["test/time_scale_generalization_gap"] = float(values.max() - edge_worst)
    if len(values) > 1:
        log_scales = np.log(scales)
        metrics["test/time_scale_log_auc"] = float(
            np.trapezoid(values, x=log_scales)
            / (log_scales[-1] - log_scales[0])
        )
    else:
        metrics["test/time_scale_log_auc"] = float(values[0])
    return metrics


def init_wandb(args: argparse.Namespace, run_name: str):
    """Start W&B unless disabled, using environment defaults for child runs."""

    if args.wandb_mode == "disabled":
        return None

    # Launchers set these too; setdefault keeps explicit parent environment
    # choices while making direct invocations behave the same way.
    os.environ.setdefault("WANDB_MODE", args.wandb_mode)
    os.environ.setdefault("WANDB__SERVICE_WAIT", str(args.wandb_service_wait))
    import wandb

    if args.wandb_dir:
        Path(args.wandb_dir).mkdir(parents=True, exist_ok=True)

    return wandb.init(
        project=args.wandb_project,
        name=run_name,
        group=args.wandb_group,
        config=vars(args),
        mode=args.wandb_mode,
        dir=args.wandb_dir,
    )


def make_optimizer(
    model: nn.Module,
    args: argparse.Namespace,
) -> torch.optim.Optimizer:
    """Create Adam with an optional separate learning rate for tau parameters."""

    tau_params = []
    base_params = []
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        if "log_tau" in name:
            tau_params.append(parameter)
        else:
            base_params.append(parameter)

    param_groups = [{"params": base_params, "lr": args.lr}]
    if tau_params:
        param_groups.append({"params": tau_params, "lr": args.tau_lr or args.lr})

    return torch.optim.Adam(
        param_groups,
        betas=(args.beta1, args.beta2),
        weight_decay=args.weight_decay,
    )


def make_scheduler(
    optimizer: torch.optim.Optimizer,
    args: argparse.Namespace,
) -> torch.optim.lr_scheduler.LambdaLR | None:
    """Create the SHD warmup/cosine scheduler when requested."""

    if not args.use_scheduler:
        return None

    def lr_lambda(epoch_index: int) -> float:
        epoch = epoch_index + 1
        if args.warmup_epochs > 0 and epoch <= args.warmup_epochs:
            return epoch / args.warmup_epochs
        remaining_epochs = max(args.epochs - args.warmup_epochs, 1)
        progress = min(max(epoch - args.warmup_epochs, 0), remaining_epochs)
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress / remaining_epochs))
        return max(cosine, 0.0)

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)


def make_model(args: argparse.Namespace) -> nn.Module:
    """Instantiate the dataset-specific residual/heterogeneous SNN."""

    if args.dataset == "fashion-mnist":
        return ResidualHeteroSNN(
            width=args.width,
            use_residual=args.use_residual,
            use_heterogeneity=args.use_heterogeneity,
            train_tau=args.train_tau,
            connect_f=args.connect_f,
            tau_mean=args.tau_mean,
            tau_distribution=args.tau_distribution,
            tau_distribution_param=args.tau_distribution_param,
        )

    if args.dataset == "shd":
        return SHDResidualHeteroSNN(
            input_size=args.input_size,
            hidden_size=args.hidden_size,
            num_classes=20,
            depth=args.depth,
            use_residual=args.use_residual,
            use_heterogeneity=args.use_heterogeneity,
            train_tau=args.train_tau,
            connect_f=args.connect_f,
            tau_m_init=args.tau_m_init,
            tau_s_init=args.tau_s_init,
            tau_distribution=args.tau_distribution,
            tau_distribution_param=args.tau_distribution_param,
            dt=args.dt,
            surrogate_alpha=args.surrogate_alpha,
        )

    raise ValueError(f"Unsupported dataset: {args.dataset}")


def checkpoint_payload(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LambdaLR | None,
    args: argparse.Namespace,
    epoch: int,
    best_test_acc: float,
) -> dict:
    """Build the checkpoint dictionary saved for best and latest weights."""

    payload = {
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "args": vars(args),
        "epoch": epoch,
        "best_test_acc": best_test_acc,
    }
    if scheduler is not None:
        payload["scheduler"] = scheduler.state_dict()
    return payload


def main() -> None:
    args = parse_args()
    apply_dataset_defaults(args)
    if args.epochs < 1:
        raise ValueError("epochs must be positive")
    if args.warmup_epochs < 0:
        raise ValueError("warmup_epochs must be non-negative")
    if args.eval_extra_every_epochs < 0:
        raise ValueError("eval_extra_every_epochs must be non-negative")

    set_seed(args.seed, args.deterministic)
    device = resolve_device(args.device)
    run_name = make_run_name(args)
    args.git_commit = get_git_commit()
    eval_time_scales = parse_float_list(args.shd_eval_time_scales)

    output_dir = Path(args.output_dir) / run_name
    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / "args.json").open("w", encoding="utf-8") as args_file:
        json.dump(vars(args), args_file, indent=2, sort_keys=True)

    train_loader, test_loader = make_data_loaders(args)
    extra_eval_loaders = {}
    if args.dataset == "shd":
        extra_eval_loaders = {
            time_scale: make_shd_eval_loader(args, time_scale)
            for time_scale in eval_time_scales
        }
    model = make_model(args).to(device)
    model.clamp_tau_(args.tau_min, args.tau_max)
    optimizer = make_optimizer(model, args)
    scheduler = make_scheduler(optimizer, args)
    scaler = torch.cuda.amp.GradScaler() if args.amp and device.type == "cuda" else None
    wandb_run = init_wandb(args, run_name)

    best_test_acc = -1.0
    for epoch in range(1, args.epochs + 1):
        train_loss, train_acc = train_one_epoch(
            model,
            train_loader,
            optimizer,
            device,
            args.max_train_batches,
            scaler,
            args.tau_min,
            args.tau_max,
        )
        test_loss, test_acc = evaluate(
            model,
            test_loader,
            device,
            args.max_test_batches,
        )
        if scheduler is not None:
            scheduler.step()

        # checkpoint_best.pth is the completion signal used by relaunch tooling.
        if test_acc > best_test_acc:
            best_test_acc = test_acc
            torch.save(
                checkpoint_payload(
                    model,
                    optimizer,
                    scheduler,
                    args,
                    epoch,
                    best_test_acc,
                ),
                output_dir / "checkpoint_best.pth",
            )

        should_eval_extra = bool(extra_eval_loaders) and (
            epoch == args.epochs
            or (
                args.eval_extra_every_epochs > 0
                and epoch % args.eval_extra_every_epochs == 0
            )
        )
        metrics = {
            "epoch": epoch,
            "lr": optimizer.param_groups[0]["lr"],
            "train/loss": train_loss,
            "train/accuracy": train_acc,
            "test/loss": test_loss,
            "test/accuracy": test_acc,
            "test/best_accuracy": best_test_acc,
        }
        metrics.update(model.tau_stats())
        metrics.update(model.spike_rate_stats())
        if should_eval_extra:
            metrics.update(
                evaluate_time_scale_sweep(
                    model,
                    extra_eval_loaders,
                    device,
                    args.max_test_batches,
                )
            )
        if wandb_run is not None:
            wandb_run.log(metrics, step=epoch)
        print(
            f"epoch={epoch} train_loss={train_loss:.4f} train_acc={train_acc:.4f} "
            f"test_loss={test_loss:.4f} test_acc={test_acc:.4f} best_test_acc={best_test_acc:.4f}"
        )
        if should_eval_extra:
            print(
                "time_scale_auc="
                f"{metrics['test/time_scale_log_auc']:.4f} "
                "time_scale_worst="
                f"{metrics['test/time_scale_worst_accuracy']:.4f}"
            )

    torch.save(
        checkpoint_payload(
            model,
            optimizer,
            scheduler,
            args,
            args.epochs,
            best_test_acc,
        ),
        output_dir / "checkpoint_latest.pth",
    )
    if hasattr(model, "collect_tau_values"):
        torch.save(model.collect_tau_values(), output_dir / "tau_values.pt")
    if wandb_run is not None:
        wandb_run.finish()


if __name__ == "__main__":
    main()
