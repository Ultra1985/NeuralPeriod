"""SIREN models for periodic extrapolation experiments."""

import math

import torch
from torch import nn


class SineLayer(nn.Module):
    """Linear layer followed by a sinusoidal activation."""

    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        *,
        is_first: bool = False,
        omega_0: float = 30.0,
    ) -> None:
        super().__init__()

        if omega_0 <= 0:
            raise ValueError("omega_0 must be greater than zero")

        self.input_dim = input_dim
        self.is_first = is_first
        self.omega_0 = omega_0

        self.linear = nn.Linear(
            input_dim,
            output_dim,
        )

        self.reset_parameters()

    def reset_parameters(self) -> None:
        """Initialize weights using the SIREN initialization scheme."""

        with torch.no_grad():
            if self.is_first:
                bound = 1.0 / self.input_dim
            else:
                bound = math.sqrt(
                    6.0 / self.input_dim
                ) / self.omega_0

            self.linear.weight.uniform_(
                -bound,
                bound,
            )

    def forward(
        self,
        x: torch.Tensor,
    ) -> torch.Tensor:
        """Apply the linear transformation and sine activation."""

        return torch.sin(
            self.omega_0 * self.linear(x)
        )


class SIREN(nn.Module):
    """Sinusoidal Representation Network."""

    def __init__(
        self,
        input_dim: int = 1,
        hidden_dim: int = 128,
        hidden_layers: int = 3,
        output_dim: int = 1,
        first_omega_0: float = 30.0,
        hidden_omega_0: float = 30.0,
    ) -> None:
        super().__init__()

        if hidden_layers < 1:
            raise ValueError(
                "hidden_layers must be at least 1"
            )

        layers: list[nn.Module] = [
            SineLayer(
                input_dim,
                hidden_dim,
                is_first=True,
                omega_0=first_omega_0,
            )
        ]

        for _ in range(hidden_layers - 1):
            layers.append(
                SineLayer(
                    hidden_dim,
                    hidden_dim,
                    omega_0=hidden_omega_0,
                )
            )

        final_layer = nn.Linear(
            hidden_dim,
            output_dim,
        )

        final_bound = math.sqrt(
            6.0 / hidden_dim
        ) / hidden_omega_0

        with torch.no_grad():
            final_layer.weight.uniform_(
                -final_bound,
                final_bound,
            )

        layers.append(final_layer)

        self.network = nn.Sequential(*layers)

    def forward(
        self,
        x: torch.Tensor,
    ) -> torch.Tensor:
        """Run a forward pass through the SIREN."""

        return self.network(x)