"""Tests for NeuralPeriod training utilities."""

import torch

from neuralperiod.data.periodic import generate_periodic_dataset
from neuralperiod.models.mlp import MLP
from neuralperiod.training.trainer import train_model


def test_training_reduces_loss() -> None:
    """Training should reduce loss on a simple periodic dataset."""

    torch.manual_seed(42)

    dataset = generate_periodic_dataset(
        train_points=64,
        test_points=64,
    )

    model = MLP(
        hidden_dim=32,
        hidden_layers=2,
    )

    result = train_model(
        model=model,
        x_train=dataset.x_train,
        y_train=dataset.y_train,
        epochs=100,
        learning_rate=1e-3,
    )

    assert len(result.losses) == 100

    assert result.losses[-1] < result.losses[0]
    