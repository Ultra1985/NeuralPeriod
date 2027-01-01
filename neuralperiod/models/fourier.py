"""Fourier feature MLP baseline for periodic extrapolation."""

import torch
from torch import nn

from neuralperiod.models.mlp import MLP


class FourierFeatures(nn.Module):
    """Map inputs to ``[sin(2πxB), cos(2πxB)]`` with fixed frequencies ``B``."""

    def __init__(
        self,
        input_dim: int = 1,
        num_frequencies: int = 16,
        scale: float = 1.0,
    ) -> None:
        super().__init__()

        if input_dim < 1:
            raise ValueError("input_dim must be at least 1")

        if num_frequencies < 1:
            raise ValueError("num_frequencies must be at least 1")

        if scale <= 0:
            raise ValueError("scale must be greater than zero")

        # Fixed (not trained) Gaussian frequencies, as in Tancik et al. 2020.
        self.register_buffer(
            "frequencies",
            torch.randn(input_dim, num_frequencies) * scale,
        )

        self.output_dim = 2 * num_frequencies

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return the sinusoidal encoding of ``x``."""

        projection = 2 * torch.pi * x @ self.frequencies

        return torch.cat(
            [torch.sin(projection), torch.cos(projection)],
            dim=-1,
        )


class FourierMLP(nn.Module):
    """Tanh MLP that receives Fourier-encoded inputs."""

    def __init__(
        self,
        input_dim: int = 1,
        hidden_dim: int = 128,
        hidden_layers: int = 3,
        output_dim: int = 1,
        num_frequencies: int = 16,
        scale: float = 1.0,
    ) -> None:
        super().__init__()

        self.features = FourierFeatures(
            input_dim=input_dim,
            num_frequencies=num_frequencies,
            scale=scale,
        )

        self.mlp = MLP(
            input_dim=self.features.output_dim,
            hidden_dim=hidden_dim,
            hidden_layers=hidden_layers,
            output_dim=output_dim,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Encode the inputs and run the MLP."""

        return self.mlp(self.features(x))
