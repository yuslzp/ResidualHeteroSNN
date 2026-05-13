"""Models that combine SEW residual blocks with heterogeneous LIF neurons.

This module contains the original compact convolutional Fashion-MNIST model and
the newer linear SHD model. Both expose tau and spike-rate diagnostics for
experiment logging.
"""

from __future__ import annotations

import math
from typing import Literal

import torch
from torch import nn

from .blocks import LinearPlainBlock, LinearSEWBlock, TimeDistributedLinearLIF
from .neurons import HeteroLIF, MembraneReadout, TauDistribution as StepTauDistribution


ConnectFunction = Literal["ADD", "AND", "IAND"]
TauDistribution = Literal["constant", "gamma", "normal", "uniform"]


class SpikeSurrogate(torch.autograd.Function):
    """Binary spike with a smooth surrogate gradient."""

    @staticmethod
    def forward(ctx, membrane_minus_threshold: torch.Tensor) -> torch.Tensor:
        ctx.save_for_backward(membrane_minus_threshold)
        return (membrane_minus_threshold >= 0).to(membrane_minus_threshold.dtype)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor) -> torch.Tensor:
        (membrane_minus_threshold,) = ctx.saved_tensors
        grad = 1.0 / (1.0 + math.pi * math.pi * membrane_minus_threshold.square())
        return grad_output * grad


spike_surrogate = SpikeSurrogate.apply


def _sample_tau(
    channels: int,
    mean: float,
    distribution: TauDistribution,
    distribution_param: float,
    device: torch.device | None = None,
) -> torch.Tensor:
    """Sample positive per-channel tau values for the Fashion-MNIST LIF."""
    if channels < 1:
        raise ValueError("channels must be positive")
    if mean <= 1.0:
        raise ValueError("mean tau must be greater than 1.0 for stable LIF updates")
    if distribution_param <= 0:
        raise ValueError("tau distribution parameter must be positive")

    if distribution == "constant":
        tau = torch.full((channels,), mean, device=device)
    elif distribution == "gamma":
        concentration = torch.full((channels,), distribution_param, device=device)
        rate = concentration / mean
        tau = torch.distributions.Gamma(concentration, rate).sample()
    elif distribution == "normal":
        std = mean / math.sqrt(distribution_param)
        tau = torch.normal(mean=mean, std=std, size=(channels,), device=device)
    elif distribution == "uniform":
        tau = torch.empty(channels, device=device).uniform_(1.01, distribution_param)
    else:
        raise ValueError(f"Unsupported tau distribution: {distribution}")

    return tau.clamp_min(1.01)


class MultiStepHeterogeneousLIF(nn.Module):
    """Multi-step LIF neuron with optional per-channel time constants.

    This Fashion-MNIST neuron uses one decay constant per channel and stores it
    as ``log_tau`` so trained tau values remain positive. Inputs are time-major
    tensors with shape ``[T, N, C, ...]``.
    """

    def __init__(
        self,
        channels: int,
        *,
        use_heterogeneity: bool,
        train_tau: bool,
        tau_mean: float = 2.0,
        tau_distribution: TauDistribution = "gamma",
        tau_distribution_param: float = 3.0,
        v_threshold: float = 1.0,
        v_reset: float = 0.0,
        detach_reset: bool = True,
    ) -> None:
        super().__init__()
        self.channels = channels
        self.use_heterogeneity = use_heterogeneity
        self.v_threshold = v_threshold
        self.v_reset = v_reset
        self.detach_reset = detach_reset
        self.last_spike_rate = 0.0

        tau_channels = channels if use_heterogeneity else 1
        if use_heterogeneity:
            tau = _sample_tau(
                tau_channels,
                tau_mean,
                tau_distribution,
                tau_distribution_param,
            )
        else:
            tau = torch.full((tau_channels,), tau_mean)

        log_tau = tau.log()
        if train_tau:
            self.log_tau = nn.Parameter(log_tau)
        else:
            self.register_buffer("log_tau", log_tau)

    @property
    def tau(self) -> torch.Tensor:
        return self.log_tau.exp().clamp_min(1.01)

    def clamp_tau_(self, tau_min: float, tau_max: float | None) -> None:
        """Clamp log-space tau storage in-place after optimizer updates."""
        if tau_min <= 1.0:
            raise ValueError("tau_min must be greater than 1.0")
        with torch.no_grad():
            tau = self.log_tau.exp().clamp_min(tau_min)
            if tau_max is not None:
                if tau_max <= tau_min:
                    raise ValueError("tau_max must be greater than tau_min")
                tau = tau.clamp_max(tau_max)
            self.log_tau.copy_(tau.log())

    def forward(self, input_sequence: torch.Tensor) -> torch.Tensor:
        if input_sequence.dim() < 3:
            raise ValueError("input_sequence must have shape [T, N, C, ...]")
        if input_sequence.shape[2] != self.channels:
            raise ValueError(
                f"Expected {self.channels} channels, got {input_sequence.shape[2]}"
            )

        tau_shape = [1, self.tau.numel()] + [1] * (input_sequence.dim() - 3)
        tau = self.tau.view(*tau_shape).to(input_sequence.device, input_sequence.dtype)

        voltage = torch.zeros_like(input_sequence[0])
        spikes = []
        for current in input_sequence:
            hidden_voltage = voltage + (current - (voltage - self.v_reset)) / tau
            spike = spike_surrogate(hidden_voltage - self.v_threshold)
            # Detaching the reset mask avoids a second gradient path through the
            # hard reset while preserving the surrogate gradient of the spike.
            reset_spike = spike.detach() if self.detach_reset else spike
            voltage = hidden_voltage * (1.0 - reset_spike) + self.v_reset * reset_spike
            spikes.append(spike)

        output = torch.stack(spikes, dim=0)
        self.last_spike_rate = float(output.detach().mean().cpu())
        return output


class TimeDistributedConvLIF(nn.Module):
    """Apply Conv-BN to every time step, followed by a multi-step LIF neuron.

    Convolution and batch norm are stateless across time; temporal state lives
    only in the following LIF module.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        *,
        use_heterogeneity: bool,
        train_tau: bool,
        tau_mean: float,
        tau_distribution: TauDistribution,
        tau_distribution_param: float,
        kernel_size: int = 3,
    ) -> None:
        super().__init__()
        padding = kernel_size // 2
        self.ann = nn.Sequential(
            nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size=kernel_size,
                padding=padding,
                bias=False,
            ),
            nn.BatchNorm2d(out_channels),
        )
        self.lif = MultiStepHeterogeneousLIF(
            out_channels,
            use_heterogeneity=use_heterogeneity,
            train_tau=train_tau,
            tau_mean=tau_mean,
            tau_distribution=tau_distribution,
            tau_distribution_param=tau_distribution_param,
        )

    def forward(self, input_sequence: torch.Tensor) -> torch.Tensor:
        time_steps, batch_size = input_sequence.shape[:2]
        flat_input = input_sequence.flatten(0, 1)
        flat_output = self.ann(flat_input)
        output_shape = (time_steps, batch_size, *flat_output.shape[1:])
        return self.lif(flat_output.view(output_shape))


class TimeDistributedMaxPool(nn.Module):
    """Apply max pooling to each time step independently."""

    def __init__(self, kernel_size: int) -> None:
        super().__init__()
        self.pool = nn.MaxPool2d(kernel_size)

    def forward(self, input_sequence: torch.Tensor) -> torch.Tensor:
        time_steps, batch_size = input_sequence.shape[:2]
        flat_input = input_sequence.flatten(0, 1)
        flat_output = self.pool(flat_input)
        output_shape = (time_steps, batch_size, *flat_output.shape[1:])
        return flat_output.view(output_shape)


class SpikingBlock(nn.Module):
    """Two-layer spiking block with optional SEW residual connection.

    The residual path combines binary spike tensors with the block input using
    the selected SEW operation. ``ADD`` intentionally does not clamp the sum.
    """

    def __init__(
        self,
        channels: int,
        *,
        use_residual: bool,
        connect_f: ConnectFunction,
        use_heterogeneity: bool,
        train_tau: bool,
        tau_mean: float,
        tau_distribution: TauDistribution,
        tau_distribution_param: float,
    ) -> None:
        super().__init__()
        self.use_residual = use_residual
        self.connect_f = connect_f.upper()
        if self.connect_f not in {"ADD", "AND", "IAND"}:
            raise ValueError(f"Unsupported SEW connection function: {connect_f}")

        self.conv = nn.Sequential(
            TimeDistributedConvLIF(
                channels,
                channels,
                use_heterogeneity=use_heterogeneity,
                train_tau=train_tau,
                tau_mean=tau_mean,
                tau_distribution=tau_distribution,
                tau_distribution_param=tau_distribution_param,
            ),
            TimeDistributedConvLIF(
                channels,
                channels,
                use_heterogeneity=use_heterogeneity,
                train_tau=train_tau,
                tau_mean=tau_mean,
                tau_distribution=tau_distribution,
                tau_distribution_param=tau_distribution_param,
            ),
        )

    def forward(self, input_sequence: torch.Tensor) -> torch.Tensor:
        residual_output = self.conv(input_sequence)
        if not self.use_residual:
            return residual_output
        if self.connect_f == "ADD":
            # Keep SEW ADD behavior explicit: values can exceed one until the
            # next spiking layer integrates and thresholds them.
            return residual_output + input_sequence
        if self.connect_f == "AND":
            return residual_output * input_sequence
        if self.connect_f == "IAND":
            return input_sequence * (1.0 - residual_output)
        raise RuntimeError(f"Unhandled connection function: {self.connect_f}")


class ResidualHeteroSNN(nn.Module):
    """Small SEW-style SNN with switchable residuals and LIF heterogeneity.

    The public forward API accepts batch-major encoded Fashion-MNIST frames
    ``[N, T, 1, 28, 28]`` and converts to the time-major layout used internally.
    """

    def __init__(
        self,
        *,
        num_classes: int = 10,
        width: int = 16,
        use_residual: bool = True,
        use_heterogeneity: bool = True,
        train_tau: bool = False,
        connect_f: ConnectFunction = "ADD",
        tau_mean: float = 2.0,
        tau_distribution: TauDistribution = "gamma",
        tau_distribution_param: float = 3.0,
    ) -> None:
        super().__init__()
        if width < 1:
            raise ValueError("width must be positive")

        common_kwargs = {
            "use_heterogeneity": use_heterogeneity,
            "train_tau": train_tau,
            "tau_mean": tau_mean,
            "tau_distribution": tau_distribution,
            "tau_distribution_param": tau_distribution_param,
        }

        self.stem = TimeDistributedConvLIF(1, width, **common_kwargs)
        self.features = nn.Sequential(
            SpikingBlock(
                width,
                use_residual=use_residual,
                connect_f=connect_f,
                **common_kwargs,
            ),
            TimeDistributedMaxPool(2),
            SpikingBlock(
                width,
                use_residual=use_residual,
                connect_f=connect_f,
                **common_kwargs,
            ),
            TimeDistributedMaxPool(2),
        )
        self.classifier = nn.Linear(width * 7 * 7, num_classes)

    def clamp_tau_(self, tau_min: float, tau_max: float | None) -> None:
        for module in self.modules():
            if isinstance(module, MultiStepHeterogeneousLIF):
                module.clamp_tau_(tau_min, tau_max)

    def tau_stats(self) -> dict[str, float]:
        taus = [
            module.tau.detach().flatten().cpu()
            for module in self.modules()
            if isinstance(module, MultiStepHeterogeneousLIF)
        ]
        if not taus:
            return {}
        tau = torch.cat(taus)
        return {
            "tau/min": float(tau.min()),
            "tau/mean": float(tau.mean()),
            "tau/std": float(tau.std(unbiased=False)),
            "tau/max": float(tau.max()),
        }

    def spike_rate_stats(self) -> dict[str, float]:
        stats = {}
        lif_index = 0
        for module in self.modules():
            if isinstance(module, MultiStepHeterogeneousLIF):
                stats[f"spike_rate/lif_{lif_index}"] = module.last_spike_rate
                lif_index += 1
        return stats

    def forward(self, frames: torch.Tensor) -> torch.Tensor:
        if frames.dim() != 5:
            raise ValueError("frames must have shape [N, T, C, H, W]")
        if frames.shape[2:] != (1, 28, 28):
            raise ValueError(f"Expected Fashion-MNIST frames [N, T, 1, 28, 28], got {frames.shape}")

        sequence = frames.permute(1, 0, 2, 3, 4).contiguous()
        sequence = self.stem(sequence)
        sequence = self.features(sequence)
        pooled = sequence.mean(dim=0)
        return self.classifier(pooled.flatten(1))


def _summarize_tau(prefix: str, values: torch.Tensor) -> dict[str, float]:
    """Return scalar tau summary statistics suitable for W&B logging."""
    return {
        f"{prefix}/min": float(values.min()),
        f"{prefix}/p05": float(torch.quantile(values, 0.05)),
        f"{prefix}/mean": float(values.mean()),
        f"{prefix}/p50": float(torch.quantile(values, 0.50)),
        f"{prefix}/p95": float(torch.quantile(values, 0.95)),
        f"{prefix}/std": float(values.std(unbiased=False)),
        f"{prefix}/max": float(values.max()),
    }


class SHDResidualHeteroSNN(nn.Module):
    """Depth-scalable SHD network with optional SEW residual blocks.

    SHD inputs are dense spike bins with shape ``[N, T, input_size]``. Hidden
    layers use explicit synaptic and membrane tau values from ``neurons.py``;
    the final membrane readout is reduced over time by max pooling.
    """

    def __init__(
        self,
        *,
        input_size: int = 700,
        hidden_size: int = 128,
        num_classes: int = 20,
        depth: int = 2,
        use_residual: bool = True,
        use_heterogeneity: bool = True,
        train_tau: bool = True,
        connect_f: ConnectFunction = "ADD",
        tau_m_init: float = 20.0,
        tau_s_init: float = 10.0,
        tau_distribution: StepTauDistribution = "gamma",
        tau_distribution_param: float = 3.0,
        dt: float = 1.0,
        surrogate_alpha: float = 2.0,
    ) -> None:
        super().__init__()
        if input_size < 1:
            raise ValueError("input_size must be positive")
        if hidden_size < 1:
            raise ValueError("hidden_size must be positive")
        if num_classes < 1:
            raise ValueError("num_classes must be positive")
        if depth < 0:
            raise ValueError("depth must be non-negative")

        common_kwargs = {
            "heterogeneous": use_heterogeneity,
            "train_tau": train_tau,
            "tau_m_init": tau_m_init,
            "tau_s_init": tau_s_init,
            "dt": dt,
            "surrogate_alpha": surrogate_alpha,
            "tau_distribution": tau_distribution,
            "tau_distribution_param": tau_distribution_param,
        }

        self.input_size = input_size
        self.stem = TimeDistributedLinearLIF(input_size, hidden_size, **common_kwargs)

        blocks: list[nn.Module] = []
        for _ in range(depth):
            if use_residual:
                blocks.append(
                    LinearSEWBlock(
                        hidden_size,
                        connect_f=connect_f,
                        **common_kwargs,
                    )
                )
            else:
                blocks.append(LinearPlainBlock(hidden_size, **common_kwargs))
        self.blocks = nn.Sequential(*blocks)
        self.readout = MembraneReadout(
            hidden_size,
            num_classes,
            heterogeneous=use_heterogeneity,
            train_tau=train_tau,
            tau_m_init=tau_m_init,
            tau_s_init=tau_s_init,
            dt=dt,
            init_distribution=tau_distribution,
            tau_distribution_param=tau_distribution_param,
        )

    def clamp_tau_(self, tau_min: float, tau_max: float | None) -> None:
        for module in self.modules():
            if hasattr(module, "clamp_tau_") and module is not self:
                module.clamp_tau_(tau_min, tau_max)

    def tau_stats(self) -> dict[str, float]:
        tau_m_values = []
        tau_s_values = []
        for module in self.modules():
            if isinstance(module, (HeteroLIF, MembraneReadout)):
                tau_m_values.append(module.tau_m.detach().flatten().cpu())
                tau_s_values.append(module.tau_s.detach().flatten().cpu())

        if not tau_m_values:
            return {}

        stats = {}
        stats.update(_summarize_tau("tau_m", torch.cat(tau_m_values)))
        stats.update(_summarize_tau("tau_s", torch.cat(tau_s_values)))
        return stats

    def spike_rate_stats(self) -> dict[str, float]:
        stats = {}
        lif_index = 0
        for module in self.modules():
            if isinstance(module, HeteroLIF):
                stats[f"spike_rate/lif_{lif_index}"] = module.last_spike_rate
                lif_index += 1
        return stats

    def collect_tau_values(self) -> dict[str, torch.Tensor]:
        values = {}
        for module_name, module in self.named_modules():
            if isinstance(module, (HeteroLIF, MembraneReadout)):
                values[f"{module_name}.tau_m"] = module.tau_m.detach().cpu()
                values[f"{module_name}.tau_s"] = module.tau_s.detach().cpu()
        return values

    def forward(self, spikes: torch.Tensor) -> torch.Tensor:
        if spikes.dim() != 3:
            raise ValueError("spikes must have shape [N, T, input_size]")
        if spikes.shape[2] != self.input_size:
            raise ValueError(
                f"Expected SHD spikes [N, T, {self.input_size}], got {tuple(spikes.shape)}"
            )

        sequence = spikes.permute(1, 0, 2).contiguous()
        sequence = self.stem(sequence)
        sequence = self.blocks(sequence)
        membrane = self.readout(sequence)
        # SHD labels are tied to whether a class is strongly supported at any
        # point in the utterance, so the readout uses max-over-time logits.
        return membrane.max(dim=0).values
