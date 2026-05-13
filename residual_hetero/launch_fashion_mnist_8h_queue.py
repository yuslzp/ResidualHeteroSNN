"""Launch the planned 8-hour Fashion-MNIST tuning queue across GPUs.

This older launcher schedules at most one child process per listed GPU without
shared slot locks. It still writes a queue manifest and per-run launcher logs
so completed 8-hour results can be audited after the fact.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path


FEATURE_COMBOS = [
    (True, True),
    (True, False),
    (False, True),
    (False, False),
]


@dataclass(frozen=True)
class RunSpec:
    name: str
    seed: int
    input_encoding: str
    use_residual: bool
    use_heterogeneity: bool
    train_tau: bool
    tau_mean: float = 2.0
    tau_distribution_param: float = 3.0


def parse_args() -> argparse.Namespace:
    """Parse queue defaults for the fixed Fashion-MNIST experiment grid."""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--python-bin", default=sys.executable)
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--download", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--output-dir", default="residual_hetero/runs_fashion_mnist_8h")
    parser.add_argument("--wandb-project", default="residual-hetero-fashion-mnist")
    parser.add_argument("--wandb-group", default="fashion-mnist-8h-debug")
    parser.add_argument("--wandb-service-wait", type=int, default=300)
    parser.add_argument("--gpu-ids", default="0,1,2,3", help="Comma-separated physical GPU ids")
    parser.add_argument("--launch-stagger-seconds", type=float, default=20.0)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--tau-lr", type=float, default=None)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--time-steps", type=int, default=4)
    parser.add_argument("--width", type=int, default=16)
    parser.add_argument("--connect-f", choices=["ADD", "AND", "IAND"], default="ADD")
    parser.add_argument("--tau-distribution", choices=["gamma", "normal", "uniform"], default="gamma")
    parser.add_argument("--tau-min", type=float, default=1.01)
    parser.add_argument("--tau-max", type=float, default=None)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--continue-on-error", action="store_true")
    return parser.parse_args()


def feature_name(use_residual: bool, use_heterogeneity: bool) -> str:
    residual = "residual" if use_residual else "plain"
    hetero = "hetero" if use_heterogeneity else "homogeneous"
    return f"{residual}_{hetero}"


def make_run_specs() -> list[RunSpec]:
    """Enumerate the baseline, temporal encoding, and tau-sweep runs."""

    specs: list[RunSpec] = []

    for seed in [1000, 2020, 3407, 7777]:
        for use_residual, use_heterogeneity in FEATURE_COMBOS:
            combo = feature_name(use_residual, use_heterogeneity)
            specs.append(
                RunSpec(
                    name=f"baseline_repeat_s{seed}_{combo}",
                    seed=seed,
                    input_encoding="repeat",
                    use_residual=use_residual,
                    use_heterogeneity=use_heterogeneity,
                    train_tau=False,
                )
            )

    for input_encoding in ["latency", "poisson"]:
        for seed in [1000, 2020, 3407]:
            for use_residual, use_heterogeneity in FEATURE_COMBOS:
                combo = feature_name(use_residual, use_heterogeneity)
                specs.append(
                    RunSpec(
                        name=f"temporal_{input_encoding}_s{seed}_{combo}",
                        seed=seed,
                        input_encoding=input_encoding,
                        use_residual=use_residual,
                        use_heterogeneity=use_heterogeneity,
                        train_tau=False,
                    )
                )

    for seed in [2020, 3407]:
        for tau_mean in [2.0, 4.0, 8.0]:
            for tau_distribution_param in [3.0, 10.0]:
                for train_tau in [False, True]:
                    tau_mode = "train_tau" if train_tau else "fixed_tau"
                    specs.append(
                        RunSpec(
                            name=(
                                f"tau_latency_s{seed}_tm{tau_mean:g}_"
                                f"tp{tau_distribution_param:g}_{tau_mode}_residual_hetero"
                            ),
                            seed=seed,
                            input_encoding="latency",
                            use_residual=True,
                            use_heterogeneity=True,
                            train_tau=train_tau,
                            tau_mean=tau_mean,
                            tau_distribution_param=tau_distribution_param,
                        )
                    )

    return specs


def bool_flag(name: str, enabled: bool) -> str:
    return f"--{name}" if enabled else f"--no-{name}"


def build_command(args: argparse.Namespace, spec: RunSpec) -> list[str]:
    """Build the exact ``residual_hetero.train`` command for one run."""

    command = [
        args.python_bin,
        "-m",
        "residual_hetero.train",
        "--data-dir",
        args.data_dir,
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
        "--input-encoding",
        spec.input_encoding,
        "--width",
        str(args.width),
        bool_flag("use-residual", spec.use_residual),
        bool_flag("use-heterogeneity", spec.use_heterogeneity),
        bool_flag("train-tau", spec.train_tau),
        "--connect-f",
        args.connect_f,
        "--tau-mean",
        str(spec.tau_mean),
        "--tau-distribution",
        args.tau_distribution,
        "--tau-distribution-param",
        str(spec.tau_distribution_param),
        "--tau-min",
        str(args.tau_min),
        "--wandb-mode",
        "online",
        "--wandb-project",
        args.wandb_project,
        "--wandb-group",
        args.wandb_group,
        "--wandb-dir",
        str(Path(args.output_dir) / "_wandb" / spec.name),
        "--wandb-service-wait",
        str(args.wandb_service_wait),
    ]
    if args.download:
        command.append("--download")
    if args.tau_lr is not None:
        command.extend(["--tau-lr", str(args.tau_lr)])
    if args.tau_max is not None:
        command.extend(["--tau-max", str(args.tau_max)])
    return command


def gpu_ids_from_arg(gpu_ids: str) -> list[str]:
    """Parse comma-separated physical GPU ids for round-robin scheduling."""

    ids = [gpu_id.strip() for gpu_id in gpu_ids.split(",") if gpu_id.strip()]
    if not ids:
        raise ValueError("--gpu-ids must include at least one id")
    return ids


def main() -> None:
    args = parse_args()
    specs = make_run_specs()
    gpu_ids = gpu_ids_from_arg(args.gpu_ids)
    output_dir = Path(args.output_dir)
    log_dir = output_dir / "_launcher_logs"
    log_dir.mkdir(parents=True, exist_ok=True)

    manifest = {
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "num_runs": len(specs),
        "gpu_ids": gpu_ids,
        "args": vars(args),
        "runs": [spec.__dict__ for spec in specs],
    }
    manifest_path = output_dir / "queue_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    if args.dry_run:
        for index, spec in enumerate(specs):
            gpu_id = gpu_ids[index % len(gpu_ids)]
            command = build_command(args, spec)
            print(f"CUDA_VISIBLE_DEVICES={gpu_id} " + " ".join(command))
        print(f"Dry run listed {len(specs)} commands.")
        return

    running: list[tuple[subprocess.Popen, object, str, str]] = []
    next_index = 0
    failures: list[str] = []

    while next_index < len(specs) or running:
        while next_index < len(specs) and len(running) < len(gpu_ids):
            spec = specs[next_index]
            gpu_id = gpu_ids[next_index % len(gpu_ids)]
            command = build_command(args, spec)
            env = os.environ.copy()
            # Children see their assigned physical GPU as cuda:0, matching the
            # command built above.
            env["CUDA_VISIBLE_DEVICES"] = gpu_id
            env["WANDB_MODE"] = "online"
            env["WANDB__SERVICE_WAIT"] = str(args.wandb_service_wait)
            env["WANDB_DIR"] = str(output_dir / "_wandb" / spec.name)
            log_file = (log_dir / f"{spec.name}.log").open("w", encoding="utf-8")
            print(f"[launch] gpu={gpu_id} run={spec.name}", flush=True)
            print(" ".join(command), file=log_file, flush=True)
            process = subprocess.Popen(
                command,
                stdout=log_file,
                stderr=subprocess.STDOUT,
                env=env,
            )
            running.append((process, log_file, spec.name, gpu_id))
            next_index += 1
            if args.launch_stagger_seconds > 0 and next_index < len(specs):
                time.sleep(args.launch_stagger_seconds)

        time.sleep(10)
        still_running = []
        for process, log_file, run_name, gpu_id in running:
            return_code = process.poll()
            if return_code is None:
                still_running.append((process, log_file, run_name, gpu_id))
                continue
            log_file.close()
            print(f"[done] gpu={gpu_id} run={run_name} return_code={return_code}", flush=True)
            if return_code != 0:
                failures.append(run_name)
                if not args.continue_on_error:
                    for other_process, other_log_file, other_run_name, _ in running:
                        if other_process.poll() is None:
                            print(f"[terminate] run={other_run_name}", flush=True)
                            other_process.terminate()
                        other_log_file.close()
                    raise SystemExit(return_code)
        running = still_running

    if failures:
        print("Failed runs: " + ", ".join(failures), flush=True)
        raise SystemExit(1)
    print(f"Completed {len(specs)} runs.", flush=True)


if __name__ == "__main__":
    main()
