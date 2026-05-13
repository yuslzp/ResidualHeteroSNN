"""Dataset utilities for Spiking Heidelberg Digits HDF5 files.

The dataset converts sparse event lists from the SHD HDF5 format into dense
``[T, units]`` spike bins expected by the linear SHD model.
"""

from __future__ import annotations

from pathlib import Path

import h5py
import numpy as np
import torch
from torch.utils.data import Dataset


class SHDSpikeDataset(Dataset):
    """Load SHD event samples and bin them into fixed-length spike tensors.

    Time scaling is applied before binning. In training mode, ``lognormal`` mode
    samples a per-example scale factor and optional deletion/noise augmentation
    is applied after the deterministic event bins are built.
    """

    def __init__(
        self,
        h5_file: str | Path,
        *,
        time_steps: int,
        num_units: int = 700,
        duration_seconds: float = 1.0,
        time_scale: float = 1.0,
        time_scale_mode: str = "fixed",
        time_scale_lognormal_mu: float = 0.0,
        time_scale_lognormal_sigma: float = 0.5,
        time_scale_min: float = 0.25,
        time_scale_max: float = 4.0,
        noise_rate_hz: float = 0.0,
        delete_prob: float = 0.0,
        training: bool = False,
    ) -> None:
        if time_steps < 1:
            raise ValueError("time_steps must be positive")
        if num_units < 1:
            raise ValueError("num_units must be positive")
        if duration_seconds <= 0.0:
            raise ValueError("duration_seconds must be positive")
        if time_scale <= 0.0:
            raise ValueError("time_scale must be positive")
        if time_scale_mode not in {"fixed", "lognormal"}:
            raise ValueError(f"Unsupported time_scale_mode: {time_scale_mode}")
        if time_scale_lognormal_sigma < 0.0:
            raise ValueError("time_scale_lognormal_sigma must be non-negative")
        if time_scale_min <= 0.0:
            raise ValueError("time_scale_min must be positive")
        if time_scale_max < time_scale_min:
            raise ValueError("time_scale_max must be at least time_scale_min")
        if noise_rate_hz < 0.0:
            raise ValueError("noise_rate_hz must be non-negative")
        if not 0.0 <= delete_prob < 1.0:
            raise ValueError("delete_prob must be in [0, 1)")

        self.h5_file = Path(h5_file)
        self.time_steps = time_steps
        self.num_units = num_units
        self.duration_seconds = duration_seconds
        self.time_scale = time_scale
        self.time_scale_mode = time_scale_mode
        self.time_scale_lognormal_mu = time_scale_lognormal_mu
        self.time_scale_lognormal_sigma = time_scale_lognormal_sigma
        self.time_scale_min = time_scale_min
        self.time_scale_max = time_scale_max
        self.noise_rate_hz = noise_rate_hz
        self.delete_prob = delete_prob
        self.training = training
        self._handle: h5py.File | None = None

        with h5py.File(self.h5_file, "r") as handle:
            self.labels = handle["labels"][:].astype(np.int64)

    def __len__(self) -> int:
        return int(self.labels.shape[0])

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        handle = self._open_handle()
        times = np.asarray(handle["spikes"]["times"][index], dtype=np.float32)
        units = np.asarray(handle["spikes"]["units"][index], dtype=np.int64)

        spikes = torch.zeros((self.time_steps, self.num_units), dtype=torch.float32)
        if times.size:
            scale = self._sample_time_scale()
            scaled_times = times * scale
            # SHD times are seconds within the sample duration; events outside
            # the scaled window are dropped by the validity mask below.
            time_bins = np.floor(
                scaled_times * self.time_steps / self.duration_seconds
            ).astype(np.int64)
            valid = (
                (time_bins >= 0)
                & (time_bins < self.time_steps)
                & (units >= 0)
                & (units < self.num_units)
            )
            if valid.any():
                spikes[
                    torch.from_numpy(time_bins[valid]),
                    torch.from_numpy(units[valid]),
                ] = 1.0

        if self.training:
            spikes = self._apply_training_noise(spikes)

        return spikes, int(self.labels[index])

    def _open_handle(self) -> h5py.File:
        """Open the HDF5 handle lazily so DataLoader workers do not share it."""
        if self._handle is None:
            self._handle = h5py.File(self.h5_file, "r")
        return self._handle

    def _sample_time_scale(self) -> float:
        """Return the fixed scale, or a clipped training-time lognormal sample."""
        if self.time_scale_mode == "fixed" or not self.training:
            return self.time_scale

        sample = torch.empty((), dtype=torch.float32).log_normal_(
            self.time_scale_lognormal_mu,
            self.time_scale_lognormal_sigma,
        )
        return float(sample.clamp(self.time_scale_min, self.time_scale_max))

    def _apply_training_noise(self, spikes: torch.Tensor) -> torch.Tensor:
        """Apply simple event deletion and independent Bernoulli noise bins."""
        if self.delete_prob > 0.0:
            keep_mask = torch.rand_like(spikes) >= self.delete_prob
            spikes = spikes * keep_mask.to(spikes.dtype)

        if self.noise_rate_hz > 0.0:
            bin_seconds = self.duration_seconds / self.time_steps
            noise_prob = min(self.noise_rate_hz * bin_seconds, 1.0)
            noise = torch.rand_like(spikes) < noise_prob
            spikes = torch.maximum(spikes, noise.to(spikes.dtype))

        return spikes

    def close(self) -> None:
        if self._handle is not None:
            self._handle.close()
            self._handle = None

    def __del__(self) -> None:
        self.close()
