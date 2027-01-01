"""Tests for the Fourier feature baseline."""

import pytest
import torch

from neuralperiod.models.fourier import FourierFeatures, FourierMLP


def test_features_shape_and_range() -> None:
    features = FourierFeatures(num_frequencies=8)
    out = features(torch.randn(10, 1))

    assert out.shape == (10, 16)
    assert out.abs().max() <= 1.0


def test_frequencies_are_not_trained() -> None:
    model = FourierMLP(hidden_dim=8, hidden_layers=1)

    assert all(
        "frequencies" not in name for name, _ in model.named_parameters()
    )


def test_fourier_mlp_output_shape() -> None:
    model = FourierMLP(hidden_dim=8, hidden_layers=1)

    assert model(torch.randn(5, 1)).shape == (5, 1)


@pytest.mark.parametrize(
    "kwargs", [{"num_frequencies": 0}, {"scale": 0.0}, {"input_dim": 0}]
)
def test_invalid_arguments_rejected(kwargs) -> None:
    with pytest.raises(ValueError):
        FourierFeatures(**kwargs)
