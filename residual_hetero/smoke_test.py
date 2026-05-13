"""Fast import and forward-pass checks for residual_hetero."""

from __future__ import annotations

import itertools

import torch

from .models import ResidualHeteroSNN, SHDResidualHeteroSNN


def check_fashion_model() -> None:
    """Verify Fashion-MNIST model variants keep the expected output shape."""
    torch.manual_seed(0)
    frames = torch.rand(2, 2, 1, 28, 28)
    for use_residual, use_heterogeneity in itertools.product([False, True], repeat=2):
        model = ResidualHeteroSNN(
            width=4,
            use_residual=use_residual,
            use_heterogeneity=use_heterogeneity,
            train_tau=False,
        )
        output = model(frames)
        expected_shape = (frames.shape[0], 10)
        if output.shape != expected_shape:
            raise AssertionError(
                f"Expected {expected_shape}, got {tuple(output.shape)} for "
                f"use_residual={use_residual}, use_heterogeneity={use_heterogeneity}"
            )


def check_shd_model() -> None:
    """Verify SHD model variants run with trainable tau and tau clamping."""
    torch.manual_seed(1)
    spikes = torch.bernoulli(torch.full((2, 4, 700), 0.02))
    for use_residual, use_heterogeneity in itertools.product([False, True], repeat=2):
        model = SHDResidualHeteroSNN(
            hidden_size=8,
            depth=1,
            use_residual=use_residual,
            use_heterogeneity=use_heterogeneity,
            train_tau=True,
        )
        model.clamp_tau_(3.0, 100.0)
        output = model(spikes)
        expected_shape = (spikes.shape[0], 20)
        if output.shape != expected_shape:
            raise AssertionError(
                f"Expected {expected_shape}, got {tuple(output.shape)} for "
                f"use_residual={use_residual}, use_heterogeneity={use_heterogeneity}"
            )


def main() -> None:
    check_fashion_model()
    check_shd_model()
    print("residual_hetero smoke test passed")


if __name__ == "__main__":
    main()
