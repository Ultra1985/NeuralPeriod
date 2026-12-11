"""Tests for NeuralPeriod SIREN models."""

import pytest
import torch

from neuralperiod.models.siren import SineLayer, SIREN


def test_sine_layer_output_shape() -> None:
    """SineLayer should preserve batch dimension."""

    layer = SineLayer(
        input_dim=1,
        output_dim=32,
    )

    x = torch.randn(16, 1)

    output = layer(x)

    assert output.shape == (16, 32)


def test_sine_layer_output_range() -> None:
    """Sine activation outputs should remain within [-1, 1]."""

    layer = SineLayer(
        input_dim=1,
        output_dim=32,
    )

    x = torch.randn(64, 1)

    output = layer(x)

    assert torch.all(output <= 1.0)
    assert torch.all(output >= -1.0)


def test_siren_output_shape() -> None:
    """SIREN should produce one output per input."""

    model = SIREN()

    x = torch.randn(32, 1)

    output = model(x)

    assert output.shape == (32, 1)


def test_custom_siren_dimensions() -> None:
    """SIREN should support configurable dimensions."""

    model = SIREN(
        input_dim=2,
        hidden_dim=64,
        hidden_layers=2,
        output_dim=3,
    )

    x = torch.randn(10, 2)

    output = model(x)

    assert output.shape == (10, 3)


def test_invalid_hidden_layers() -> None:
    """SIREN should reject zero hidden layers."""

    with pytest.raises(ValueError):
        SIREN(hidden_layers=0)


def test_invalid_omega() -> None:
    """SineLayer should reject invalid frequency values."""

    with pytest.raises(ValueError):
        SineLayer(
            input_dim=1,
            output_dim=32,
            omega_0=0,
        )