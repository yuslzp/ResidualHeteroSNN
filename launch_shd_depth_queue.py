"""Launch the SHD depth x method headline experiment across all GPUs.

The queue writes a manifest, starts one child process per acquired GPU slot,
and leaves each child command as the first line of its launcher log for later
relaunch or audit.
"""

from __future__ import annotations

import argparse
import json
import os
import shlex
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path

from .gpu_slots import GpuSlot, acquire_gpu_slot, dry_run_gpu_for_index


FEATURE_COMBOS = [
    (False, False),
    (False, True),
    (True, False),
    (True, True),
]
DEPTHS = [2, 4, 8, 16]
SEEDS = [3407, 2000, 1000]


@dataclass(frozen=True)
class RunSpec:
    name: str
    seed: int
    depth: int
    use_residual: bool
    use_heterogeneity: bool


def parse_args() -> argparse.Namespace:
    """Parse queue-wide defaults that are copied into every child command."""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--python-bin", default=sys.executable)
    parser.add_argument("--shd-train-file", default="residual_hetero/shd_train.h5")
    parser.add_argument("--shd-test-file", default="residual_hetero/shd_test.h5")
    parser.add_argument("--output-dir", default="residual_hetero/runs_shd_depth")
    parser.add_argument("--wandb-project", default="residual-hetero-shd")
    parser.add_argument("--wandb-group", default="shd-depth-headline")
    parser.add_argument("--wandb-mode", choices=["offline", "online", "disabled"], default="online")
    parser.add_argument("--wandb-service-wait", type=int, default=300)
    parser.add_argument("--gpu-ids", default="auto", help="'auto' or comma-separated physical GPU ids")
    parser.add_argument("--runs-per-gpu", type=int, default=2)
    parser.add_argument("--gpu-slot-lock-dir", default="/tmp/residual_hetero_gpu_slots")
    parser.add_argument("--min-free-gpu-memory-mb", type=int, default=1024)
    parser.add_argument("--launch-stagger-seconds", type=float, default=20.0)
    parser.add_argument("--depths", default=",".join(str(depth) for depth in DEPTHS))
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--tau-lr", type=float, default=None)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--time-steps", type=int, default=100)
    parser.add_argument("--hidden-size", type=int, default=128)
    parser.add_argument("--connect-f", choices=["ADD", "AND", "IAND"], default="ADD")
    parser.add_argument("--tau-m-init", type=float, default=20.0)
    parser.add_argument("--tau-s-init", type=float, default=10.0)
    parser.add_argument("--tau-distribution", choices=["constant", "gamma", "normal", "uniform"], default="gamma")
    parser.add_argument("--tau-distribution-param", type=float, default=3.0)
    parser.add_argument("--tau-min", type=float, default=3.0)
    parser.add_argument("--tau-max", type=float, default=100.0)
    parser.add_argument("--shd-duration-seconds", type=float, default=1.0)
    parser.add_argument("--shd-noise-rate-hz", type=float, default=1.2)
    parser.add_argument("--shd-delete-prob", type=float, default=0.001)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--continue-on-error", action="store_true")
    return parser.parse_args()


def feature_name(use_residual: bool, use_heterogeneity: bool) -> str:
    residual = "sew" if use_residual else "plain"
    hetero = "hetero" if use_heterogeneity else "homogeneous"
    return f"{residual}_{hetero}"


def parse_int_list(value: str, name: str) -> list[int]:
    values = []
    for item in value.split(","):
        item = item.strip()
        if not item:
            continue
        try:
            parsed = int(item)
        except ValueError as exc:
            raise ValueError(f"{name} must be a comma-separated list of integers") from exc
        if parsed < 1:
            raise ValueError(f"{name} values must be positive")
        values.append(parsed)
    if not values:
        raise ValueError(f"{name} must include at least one value")
    return values


def make_run_specs(depths: list[int]) -> list[RunSpec]:
    """Enumerate the depth, seed, residual, and heterogeneity grid."""

    specs = []
    for depth in depths:
        for seed in SEEDS:
            for use_residual, use_heterogeneity in FEATURE_COMBOS:
                combo = feature_name(use_residual, use_heterogeneity)
                specs.append(
                    RunSpec(
                        name=f"shd_d{depth}_s{seed}_{combo}",
                        seed=seed,
                        depth=depth,
                        use_residual=use_residual,
                        use_heterogeneity=use_heterogeneity,
                    )
                )
    return specs


def bool_flag(name: str, enabled: bool) -> str:
    return f"--{name}" if enabled else f"--no-{name}"


def gpu_ids_from_arg(gpu_ids: str) -> list[str]:
    """Resolve explicit, visible, or detected physical GPU ids."""

    if gpu_ids != "auto":
        ids = [gpu_id.strip() for gpu_id in gpu_ids.split(",") if gpu_id.strip()]
        if not ids:
            raise ValueError("--gpu-ids must include at least one id")
        return ids

    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    if visible:
        ids = [gpu_id.strip() for gpu_id in visible.split(",") if gpu_id.strip()]
        if ids:
            return ids

    try:
        import torch

        count = torch.cuda.device_count()
    except Exception:
        count = 0
    if count < 1:
        raise ValueError("No GPUs detected; pass --gpu-ids explicitly to dry-run or launch")
    return [str(index) for index in range(count)]


def build_command(args: argparse.Namespace, spec: RunSpec) -> list[str]:
    """Build the exact ``residual_hetero.train`` command for one run."""

    command = [
        args.python_bin,
        "-m",
        "residual_hetero.train",
        "--dataset",
        "shd",
        "--shd-train-file",
        args.shd_train_file,
        "--shd-test-file",
        args.shd_test_file,
        "--output-dir",
        args.output_dir,
        "--run-name",
        spec.name,
        "--epochs",
        str(args.epochs),
        "--batch-size",
        str(args.batch_size),
        "--workers",
        str(args.workers),
        "--lr",
        str(args.lr),
        "--weight-decay",
        str(args.weight_decay),
        "--seed",
        str(spec.seed),
        "--device",
        "cuda:0",
        "--time-steps",
        str(args.time_steps),
        "--hidden-size",
        str(args.hidden_size),
        "--depth",
        str(spec.depth),
        bool_flag("use-residual", spec.use_residual),
        bool_flag("use-heterogeneity", spec.use_heterogeneity),
        "--train-tau",
        "--connect-f",
        args.connect_f,
        "--tau-m-init",
        str(args.tau_m_init),
        "--tau-s-init",
        str(args.tau_s_init),
        "--tau-distribution",
        args.tau_distribution,
        "--tau-distribution-param",
        str(args.tau_distribution_param),
        "--tau-min",
        str(args.tau_min),
        "--tau-max",
        str(args.tau_max),
        "--shd-duration-seconds",
        str(args.shd_duration_seconds),
        "--shd-noise-rate-hz",
        str(args.shd_noise_rate_hz),
        "--shd-delete-prob",
        str(args.shd_delete_prob),
        "--wandb-mode",
        args.wandb_mode,
        "--wandb-project",
        args.wandb_project,
        "--wandb-group",
        args.wandb_group,
        "--wandb-dir",
        str(Path(args.output_dir) / "_wandb" / spec.name),
        "--wandb-service-wait",
        str(args.wandb_service_wait),
    ]
    if args.tau_lr is not None:
        command.extend(["--tau-lr", str(args.tau_lr)])
    return command


def main() -> None:
    args = parse_args()
    if args.runs_per_gpu < 1:
        raise ValueError("--runs-per-gpu must be positive")
    if args.min_free_gpu_memory_mb < 0:
        raise ValueError("--min-free-gpu-memory-mb must be non-negative")

    depths = parse_int_list(args.depths, "--depths")
    specs = make_run_specs(depths)
    gpu_ids = gpu_ids_from_arg(args.gpu_ids)
    output_dir = Path(args.output_dir)
    log_dir = output_dir / "_launcher_logs"
    log_dir.mkdir(parents=True, exist_ok=True)

    manifest = {
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "num_runs": len(specs),
        "gpu_ids": gpu_ids,
        "runs_per_gpu": args.runs_per_gpu,
        "args": vars(args),
        "runs": [spec.__dict__ for spec in specs],
    }
    manifest_path = output_dir / "queue_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    if args.dry_run:
        for index, spec in enumerate(specs):
            gpu_id = dry_run_gpu_for_index(index, gpu_ids, args.runs_per_gpu)
            command = build_command(args, spec)
            print(f"CUDA_VISIBLE_DEVICES={gpu_id} {shlex.join(command)}")
        print(
            f"Dry run listed {len(specs)} commands across {len(gpu_ids)} GPUs "
            f"with {args.runs_per_gpu} shared locked slots per GPU."
        )
        return

    running: list[tuple[subprocess.Popen, object, str, GpuSlot]] = []
    next_index = 0
    failures: list[str] = []

    while next_index < len(specs) or running:
        while next_index < len(specs):
            # Slot locks cap aggregate concurrency even when multiple queues
            # are started from separate shells.
            slot = acquire_gpu_slot(
                gpu_ids,
                args.runs_per_gpu,
                args.gpu_slot_lock_dir,
                start_index=next_index,
                min_free_memory_mb=args.min_free_gpu_memory_mb,
            )
            if slot is None:
                break

            spec = specs[next_index]
            command = build_command(args, spec)
            env = os.environ.copy()
            # Children see their assigned physical GPU as cuda:0, matching the
            # command built above.
            env["CUDA_VISIBLE_DEVICES"] = slot.gpu_id
            env["WANDB_MODE"] = args.wandb_mode
            env["WANDB__SERVICE_WAIT"] = str(args.wandb_service_wait)
            env["WANDB_DIR"] = str(output_dir / "_wandb" / spec.name)
            env.setdefault("CUBLAS_WORKSPACE_CONFIG", ":16:8")
            env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
            log_file = (log_dir / f"{spec.name}.log").open("w", encoding="utf-8")
            print(
                f"[launch] gpu={slot.gpu_id} slot={slot.slot_index} run={spec.name}",
                flush=True,
            )
            print(shlex.join(command), file=log_file, flush=True)
            try:
                process = subprocess.Popen(
                    command,
                    stdout=log_file,
                    stderr=subprocess.STDOUT,
                    env=env,
                    # If the parent dies, the child keeps the descriptor open
                    # and therefore keeps the shared slot reserved.
                    pass_fds=(slot.file.fileno(),),
                )
            except Exception:
                log_file.close()
                slot.release()
                raise
            running.append((process, log_file, spec.name, slot))
            next_index += 1
            if args.launch_stagger_seconds > 0 and next_index < len(specs):
                time.sleep(args.launch_stagger_seconds)

        time.sleep(10)
        still_running = []
        for process, log_file, run_name, slot in running:
            return_code = process.poll()
            if return_code is None:
                still_running.append((process, log_file, run_name, slot))
                continue
            log_file.close()
            slot.release()
            print(
                f"[done] gpu={slot.gpu_id} slot={slot.slot_index} "
                f"run={run_name} return_code={return_code}",
                flush=True,
            )
            if return_code != 0:
                failures.append(run_name)
                if not args.continue_on_error:
                    for other_process, other_log_file, other_run_name, other_slot in running:
                        if other_process.poll() is None:
                            print(f"[terminate] run={other_run_name}", flush=True)
                            other_process.terminate()
                        other_log_file.close()
                        other_slot.release()
                    raise SystemExit(return_code)
        running = still_running

    if failures:
        print("Failed runs: " + ", ".join(failures), flush=True)
        raise SystemExit(1)
    print(f"Completed {len(specs)} runs.", flush=True)


if __name__ == "__main__":
    main()
