"""Baseline neural network models for NeuralPeriod."""

from typing import Type

import torch
from torch import nn


class MLP(nn.Module):
    """Configurable multilayer perceptron baseline."""

    def __init__(
        self,
        input_dim: int = 1,
        hidden_dim: int = 128,
        hidden_layers: int = 3,
        output_dim: int = 1,
        activation: Type[nn.Module] = nn.Tanh,
    ) -> None:
        super().__init__()

        if hidden_layers < 1:
            raise ValueError(
                "hidden_layers must be at least 1"
            )

        layers: list[nn.Module] = [
            nn.Linear(input_dim, hidden_dim),
            activation(),
        ]

        for _ in range(hidden_layers - 1):
            layers.extend(
                [
                    nn.Linear(hidden_dim, hidden_dim),
                    activation(),
                ]
            )

        layers.append(
            nn.Linear(hidden_dim, output_dim)
        )

        self.network = nn.Sequential(*layers)

    def forward(
        self,
        x: torch.Tensor,
    ) -> torch.Tensor:
        """Run a forward pass through the network."""
        return self.network(x)