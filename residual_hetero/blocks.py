"""Depth-scalable linear spiking blocks for SHD experiments.

These blocks operate on time-major sequences with shape ``[T, N, C]``. They are
kept separate from the convolutional Fashion-MNIST blocks so SHD-specific depth
experiments can share one implementation.
"""

from __future__ import annotations

from typing import Literal

import torch
from torch import nn

from .neurons import HeteroLIF, TauDistribution


ConnectFunction = Literal["ADD", "AND", "IAND"]


class TimeDistributedLinearLIF(nn.Module):
    """Apply Linear-BN to each time step, then a multi-step LIF.

    The ANN layer sees ``T * N`` examples; the result is reshaped back to
    time-major form before LIF state is simulated across time.
    """

    def __init__(
        self,
        input_size: int,
        output_size: int,
        *,
        heterogeneous: bool,
        train_tau: bool,
        tau_m_init: float,
        tau_s_init: float,
        dt: float,
        surrogate_alpha: float,
        tau_distribution: TauDistribution,
        tau_distribution_param: float,
    ) -> None:
        super().__init__()
        self.output_size = output_size
        self.ann = nn.Sequential(
            nn.Linear(input_size, output_size, bias=False),
            nn.BatchNorm1d(output_size),
        )
        self.lif = HeteroLIF(
            output_size,
            heterogeneous=heterogeneous,
            train_tau=train_tau,
            tau_m_init=tau_m_init,
            tau_s_init=tau_s_init,
            dt=dt,
            surrogate_alpha=surrogate_alpha,
            init_distribution=tau_distribution,
            tau_distribution_param=tau_distribution_param,
        )

    def forward(self, input_sequence: torch.Tensor) -> torch.Tensor:
        if input_sequence.dim() != 3:
            raise ValueError("input_sequence must have shape [T, N, C]")
        time_steps, batch_size = input_sequence.shape[:2]
        flat_input = input_sequence.flatten(0, 1)
        flat_output = self.ann(flat_input)
        output = flat_output.view(time_steps, batch_size, self.output_size)
        return self.lif(output)


class LinearPlainBlock(nn.Module):
    """Two Linear-BN-LIF stages without a shortcut."""

    def __init__(
        self,
        hidden_size: int,
        *,
        heterogeneous: bool,
        train_tau: bool,
        tau_m_init: float,
        tau_s_init: float,
        dt: float,
        surrogate_alpha: float,
        tau_distribution: TauDistribution,
        tau_distribution_param: float,
    ) -> None:
        super().__init__()
        kwargs = {
            "heterogeneous": heterogeneous,
            "train_tau": train_tau,
            "tau_m_init": tau_m_init,
            "tau_s_init": tau_s_init,
            "dt": dt,
            "surrogate_alpha": surrogate_alpha,
            "tau_distribution": tau_distribution,
            "tau_distribution_param": tau_distribution_param,
        }
        self.layers = nn.Sequential(
            TimeDistributedLinearLIF(hidden_size, hidden_size, **kwargs),
            TimeDistributedLinearLIF(hidden_size, hidden_size, **kwargs),
        )

    def forward(self, input_sequence: torch.Tensor) -> torch.Tensor:
        return self.layers(input_sequence)


class LinearSEWBlock(nn.Module):
    """Two Linear-BN-LIF stages with a spike-element-wise shortcut.

    ``ADD`` can produce non-binary activations, while ``AND`` and ``IAND`` keep
    outputs gated by binary spike tensors from the residual branch.
    """

    def __init__(
        self,
        hidden_size: int,
        *,
        connect_f: ConnectFunction,
        heterogeneous: bool,
        train_tau: bool,
        tau_m_init: float,
        tau_s_init: float,
        dt: float,
        surrogate_alpha: float,
        tau_distribution: TauDistribution,
        tau_distribution_param: float,
    ) -> None:
        super().__init__()
        self.connect_f = connect_f.upper()
        if self.connect_f not in {"ADD", "AND", "IAND"}:
            raise ValueError(f"Unsupported SEW connection function: {connect_f}")
        self.layers = LinearPlainBlock(
            hidden_size,
            heterogeneous=heterogeneous,
            train_tau=train_tau,
            tau_m_init=tau_m_init,
            tau_s_init=tau_s_init,
            dt=dt,
            surrogate_alpha=surrogate_alpha,
            tau_distribution=tau_distribution,
            tau_distribution_param=tau_distribution_param,
        )

    def forward(self, input_sequence: torch.Tensor) -> torch.Tensor:
        residual_output = self.layers(input_sequence)
        if self.connect_f == "ADD":
            # This follows SEW ADD literally; no post-add LIF or clipping is
            # applied here, so downstream layers may receive values above 1.
            return residual_output + input_sequence
        if self.connect_f == "AND":
            return residual_output * input_sequence
        if self.connect_f == "IAND":
            return input_sequence * (1.0 - residual_output)
        raise RuntimeError(f"Unhandled connection function: {self.connect_f}")
