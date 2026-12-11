"""Tests for NeuralPeriod models."""

import pytest
import torch

from neuralperiod.models.mlp import MLP


def test_mlp_output_shape() -> None:
    """MLP should produce one prediction per input."""

    model = MLP()

    x = torch.randn(32, 1)

    output = model(x)

    assert output.shape == (32, 1)


def test_mlp_has_trainable_parameters() -> None:
    """Baseline model should contain trainable parameters."""

    model = MLP()

    parameter_count = sum(
        parameter.numel()
        for parameter in model.parameters()
        if parameter.requires_grad
    )

    assert parameter_count > 0


def test_custom_architecture() -> None:
    """MLP should support configurable dimensions."""

    model = MLP(
        input_dim=2,
        hidden_dim=64,
        hidden_layers=2,
        output_dim=3,
    )

    x = torch.randn(16, 2)

    output = model(x)

    assert output.shape == (16, 3)


def test_invalid_hidden_layers() -> None:
    """MLP should reject architectures with no hidden layers."""

    with pytest.raises(ValueError):
        MLP(hidden_layers=0)