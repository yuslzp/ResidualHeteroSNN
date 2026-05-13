"""Reusable multi-step spiking neuron and membrane readout modules.

The SHD models use these modules for explicit synaptic and membrane filtering.
Tau values are stored in log space so optional training keeps the time constants
positive without special constraints in the optimizer.
"""

from __future__ import annotations

import math
from typing import Literal

import torch
from torch import nn


TauDistribution = Literal["constant", "gamma", "normal", "uniform"]


class ArctanSpikeSurrogate(torch.autograd.Function):
    """Binary spike with the arctan surrogate gradient used by SEW ResNet."""

    @staticmethod
    def forward(
        ctx,
        membrane_minus_threshold: torch.Tensor,
        surrogate_alpha: float,
    ) -> torch.Tensor:
        ctx.surrogate_alpha = surrogate_alpha
        ctx.save_for_backward(membrane_minus_threshold)
        return (membrane_minus_threshold >= 0).to(membrane_minus_threshold.dtype)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor) -> tuple[torch.Tensor, None]:
        (membrane_minus_threshold,) = ctx.saved_tensors
        alpha = ctx.surrogate_alpha
        scaled = (math.pi / 2.0) * alpha * membrane_minus_threshold
        grad = alpha / (2.0 * (1.0 + scaled.square()))
        return grad_output * grad, None


spike_arctan = ArctanSpikeSurrogate.apply


def sample_tau(
    num_values: int,
    mean: float,
    distribution: TauDistribution,
    distribution_param: float,
) -> torch.Tensor:
    """Sample positive tau values in simulation-step units.

    ``distribution_param`` is interpreted by distribution: gamma shape,
    inverse relative variance for normal, and upper bound for uniform.
    """

    if num_values < 1:
        raise ValueError("num_values must be positive")
    if mean <= 0.0:
        raise ValueError("mean tau must be positive")
    if distribution_param <= 0.0:
        raise ValueError("tau distribution parameter must be positive")

    if distribution == "constant":
        return torch.full((num_values,), mean)
    if distribution == "gamma":
        concentration = torch.full((num_values,), distribution_param)
        rate = concentration / mean
        return torch.distributions.Gamma(concentration, rate).sample()
    if distribution == "normal":
        std = mean / math.sqrt(distribution_param)
        return torch.normal(mean=mean, std=std, size=(num_values,)).clamp_min(1e-3)
    if distribution == "uniform":
        return torch.empty(num_values).uniform_(1e-3, distribution_param)
    raise ValueError(f"Unsupported tau distribution: {distribution}")


def _shape_for_feature_tau(input_sequence: torch.Tensor, tau: torch.Tensor) -> list[int]:
    """Return a broadcast shape that applies one tau per feature channel."""
    return [1, tau.numel()] + [1] * (input_sequence.dim() - 3)


class HeteroLIF(nn.Module):
    """Multi-step LIF with membrane and synaptic time constants.

    Input and output tensors use time-major shape ``[T, N, C, ...]``. With
    heterogeneity enabled, each feature channel has its own tau pair; otherwise
    one shared tau pair is broadcast across all channels.
    """

    def __init__(
        self,
        num_neurons: int,
        *,
        heterogeneous: bool,
        train_tau: bool,
        tau_m_init: float = 20.0,
        tau_s_init: float = 10.0,
        v_threshold: float = 1.0,
        v_reset: float = 0.0,
        dt: float = 1.0,
        surrogate_alpha: float = 2.0,
        init_distribution: TauDistribution = "gamma",
        tau_distribution_param: float = 3.0,
        detach_reset: bool = True,
    ) -> None:
        super().__init__()
        if num_neurons < 1:
            raise ValueError("num_neurons must be positive")
        if dt <= 0.0:
            raise ValueError("dt must be positive")

        self.num_neurons = num_neurons
        self.heterogeneous = heterogeneous
        self.v_threshold = v_threshold
        self.v_reset = v_reset
        self.dt = dt
        self.surrogate_alpha = surrogate_alpha
        self.detach_reset = detach_reset
        self.last_spike_rate = 0.0

        tau_count = num_neurons if heterogeneous else 1
        tau_m = sample_tau(
            tau_count,
            tau_m_init,
            init_distribution if heterogeneous else "constant",
            tau_distribution_param,
        )
        tau_s = sample_tau(
            tau_count,
            tau_s_init,
            init_distribution if heterogeneous else "constant",
            tau_distribution_param,
        )

        if train_tau:
            self.log_tau_m = nn.Parameter(tau_m.log())
            self.log_tau_s = nn.Parameter(tau_s.log())
        else:
            self.register_buffer("log_tau_m", tau_m.log())
            self.register_buffer("log_tau_s", tau_s.log())

    @property
    def tau_m(self) -> torch.Tensor:
        return self.log_tau_m.exp()

    @property
    def tau_s(self) -> torch.Tensor:
        return self.log_tau_s.exp()

    def clamp_tau_(self, tau_min: float, tau_max: float | None) -> None:
        """Clamp log-space tau storage in-place after optimizer updates."""
        if tau_min <= 0.0:
            raise ValueError("tau_min must be positive")
        if tau_max is not None and tau_max <= tau_min:
            raise ValueError("tau_max must be greater than tau_min")
        with torch.no_grad():
            for log_tau in [self.log_tau_m, self.log_tau_s]:
                tau = log_tau.exp().clamp_min(tau_min)
                if tau_max is not None:
                    tau = tau.clamp_max(tau_max)
                log_tau.copy_(tau.log())

    def forward(self, input_sequence: torch.Tensor) -> torch.Tensor:
        if input_sequence.dim() < 3:
            raise ValueError("input_sequence must have shape [T, N, C, ...]")
        if input_sequence.shape[2] != self.num_neurons:
            raise ValueError(
                f"Expected {self.num_neurons} features, got {input_sequence.shape[2]}"
            )

        tau_m = self.tau_m.to(input_sequence.device, input_sequence.dtype)
        tau_s = self.tau_s.to(input_sequence.device, input_sequence.dtype)
        tau_shape = _shape_for_feature_tau(input_sequence, tau_m)
        alpha = torch.exp(-self.dt / tau_s.view(*tau_shape))
        beta = torch.exp(-self.dt / tau_m.view(*tau_shape))

        synaptic_current = torch.zeros_like(input_sequence[0])
        membrane = torch.zeros_like(input_sequence[0])
        spikes = []

        for current in input_sequence:
            synaptic_current = alpha * synaptic_current + current
            membrane = beta * membrane + (1.0 - beta) * synaptic_current
            spike = spike_arctan(membrane - self.v_threshold, self.surrogate_alpha)
            # Detaching reset matches common surrogate-gradient LIF practice:
            # gradients flow through the spike surrogate, not the reset mask.
            reset_spike = spike.detach() if self.detach_reset else spike
            membrane = membrane * (1.0 - reset_spike) + self.v_reset * reset_spike
            spikes.append(spike)

        output = torch.stack(spikes, dim=0)
        self.last_spike_rate = float(output.detach().mean().cpu())
        return output


class MembraneReadout(nn.Module):
    """Linear readout with synaptic and membrane filtering but no output spike.

    The readout keeps the membrane trace so callers can aggregate logits over
    time, for example by taking the maximum membrane value per class.
    """

    def __init__(
        self,
        input_size: int,
        output_size: int,
        *,
        heterogeneous: bool,
        train_tau: bool,
        tau_m_init: float = 20.0,
        tau_s_init: float = 10.0,
        dt: float = 1.0,
        init_distribution: TauDistribution = "gamma",
        tau_distribution_param: float = 3.0,
    ) -> None:
        super().__init__()
        if input_size < 1:
            raise ValueError("input_size must be positive")
        if output_size < 1:
            raise ValueError("output_size must be positive")
        if dt <= 0.0:
            raise ValueError("dt must be positive")

        self.linear = nn.Linear(input_size, output_size)
        self.output_size = output_size
        self.dt = dt

        tau_count = output_size if heterogeneous else 1
        tau_m = sample_tau(
            tau_count,
            tau_m_init,
            init_distribution if heterogeneous else "constant",
            tau_distribution_param,
        )
        tau_s = sample_tau(
            tau_count,
            tau_s_init,
            init_distribution if heterogeneous else "constant",
            tau_distribution_param,
        )

        if train_tau:
            self.log_tau_m = nn.Parameter(tau_m.log())
            self.log_tau_s = nn.Parameter(tau_s.log())
        else:
            self.register_buffer("log_tau_m", tau_m.log())
            self.register_buffer("log_tau_s", tau_s.log())

    @property
    def tau_m(self) -> torch.Tensor:
        return self.log_tau_m.exp()

    @property
    def tau_s(self) -> torch.Tensor:
        return self.log_tau_s.exp()

    def clamp_tau_(self, tau_min: float, tau_max: float | None) -> None:
        """Clamp log-space tau storage in-place after optimizer updates."""
        if tau_min <= 0.0:
            raise ValueError("tau_min must be positive")
        if tau_max is not None and tau_max <= tau_min:
            raise ValueError("tau_max must be greater than tau_min")
        with torch.no_grad():
            for log_tau in [self.log_tau_m, self.log_tau_s]:
                tau = log_tau.exp().clamp_min(tau_min)
                if tau_max is not None:
                    tau = tau.clamp_max(tau_max)
                log_tau.copy_(tau.log())

    def forward(self, input_sequence: torch.Tensor) -> torch.Tensor:
        if input_sequence.dim() != 3:
            raise ValueError("input_sequence must have shape [T, N, C]")

        time_steps, batch_size = input_sequence.shape[:2]
        flat_input = input_sequence.flatten(0, 1)
        flat_current = self.linear(flat_input)
        current_sequence = flat_current.view(time_steps, batch_size, self.output_size)

        tau_m = self.tau_m.to(input_sequence.device, input_sequence.dtype)
        tau_s = self.tau_s.to(input_sequence.device, input_sequence.dtype)
        tau_shape = _shape_for_feature_tau(current_sequence, tau_m)
        alpha = torch.exp(-self.dt / tau_s.view(*tau_shape))
        beta = torch.exp(-self.dt / tau_m.view(*tau_shape))

        synaptic_current = torch.zeros_like(current_sequence[0])
        membrane = torch.zeros_like(current_sequence[0])
        membranes = []

        for current in current_sequence:
            synaptic_current = alpha * synaptic_current + current
            membrane = beta * membrane + (1.0 - beta) * synaptic_current
            membranes.append(membrane)

        return torch.stack(membranes, dim=0)
