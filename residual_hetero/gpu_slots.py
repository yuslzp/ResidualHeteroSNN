"""Shared GPU slot allocation for high-concurrency experiment launchers."""

from __future__ import annotations

import fcntl
import os
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import TextIO


@dataclass
class GpuSlot:
    """A held GPU slot lock.

    Keep the instance alive for the full lifetime of the child process using
    the slot. Launchers pass the descriptor into children so the lock also
    survives a parent launcher crash while the child process is still running.
    """

    gpu_id: str
    slot_index: int
    path: Path
    file: TextIO

    def release(self) -> None:
        if self.file.closed:
            return
        fcntl.flock(self.file.fileno(), fcntl.LOCK_UN)
        self.file.close()


def dry_run_gpu_for_index(index: int, gpu_ids: list[str], runs_per_gpu: int) -> str:
    """Return the GPU a dry-run command would use under round-robin slot order."""

    if not gpu_ids:
        raise ValueError("gpu_ids must not be empty")
    if runs_per_gpu < 1:
        raise ValueError("runs_per_gpu must be positive")
    slot_count = len(gpu_ids) * runs_per_gpu
    slot_index = index % slot_count
    return gpu_ids[slot_index % len(gpu_ids)]


def acquire_gpu_slot(
    gpu_ids: list[str],
    runs_per_gpu: int,
    lock_dir: str | Path,
    *,
    start_index: int = 0,
    min_free_memory_mb: int = 0,
) -> GpuSlot | None:
    """Try to acquire a shared GPU slot across all active launchers.

    Launchers share non-blocking ``flock`` locks in ``lock_dir``. This prevents
    two independently started experiment queues from each placing their full
    per-GPU quota on the same physical GPU.
    """

    if not gpu_ids:
        raise ValueError("gpu_ids must not be empty")
    if runs_per_gpu < 1:
        raise ValueError("runs_per_gpu must be positive")

    path = Path(lock_dir)
    path.mkdir(parents=True, exist_ok=True)

    # Memory is only a soft guard. The flock is the authoritative shared slot
    # lease; nvidia-smi can be unavailable on login nodes or inside containers.
    free_memory_mb = _query_free_gpu_memory_mb() if min_free_memory_mb > 0 else None
    total_slots = len(gpu_ids) * runs_per_gpu
    for offset in range(total_slots):
        linear_slot = (start_index + offset) % total_slots
        gpu_id = gpu_ids[linear_slot % len(gpu_ids)]
        per_gpu_slot = linear_slot // len(gpu_ids)
        lock_path = path / f"gpu_{_safe_name(gpu_id)}_slot_{per_gpu_slot}.lock"
        lock_file = lock_path.open("a+", encoding="utf-8")
        try:
            fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            lock_file.close()
            continue

        if free_memory_mb is not None:
            free_mb = free_memory_mb.get(gpu_id)
            if free_mb is not None and free_mb < min_free_memory_mb:
                fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)
                lock_file.close()
                continue

        lock_file.seek(0)
        lock_file.truncate()
        lock_file.write(f"pid={os.getpid()} gpu={gpu_id} slot={per_gpu_slot}\n")
        lock_file.flush()
        return GpuSlot(
            gpu_id=gpu_id,
            slot_index=per_gpu_slot,
            path=lock_path,
            file=lock_file,
        )

    return None


def _safe_name(value: str) -> str:
    """Convert a GPU id or UUID into a filename-safe lock component."""

    return "".join(char if char.isalnum() or char in ("-", "_") else "_" for char in value)


def _query_free_gpu_memory_mb() -> dict[str, int] | None:
    """Return free memory keyed by GPU index and UUID, or ``None`` if unavailable."""

    try:
        result = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=index,uuid,memory.free",
                "--format=csv,noheader,nounits",
            ],
            check=True,
            capture_output=True,
            text=True,
            timeout=5,
        )
    except (OSError, subprocess.SubprocessError):
        return None

    memory_by_gpu: dict[str, int] = {}
    for line in result.stdout.splitlines():
        parts = [part.strip() for part in line.split(",")]
        if len(parts) != 3:
            continue
        index, uuid, free_mb_text = parts
        try:
            free_mb = int(free_mb_text)
        except ValueError:
            continue
        memory_by_gpu[index] = free_mb
        memory_by_gpu[uuid] = free_mb
    return memory_by_gpu
