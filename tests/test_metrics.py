"""Tests for NeuralPeriod evaluation metrics."""

import pytest
import torch

from neuralperiod.evaluation.metrics import evaluate_predictions


def test_perfect_predictions_have_zero_error() -> None:
    """Perfect predictions should produce zero error."""

    targets = torch.tensor([
        [1.0],
        [0.0],
        [-1.0],
    ])

    metrics = evaluate_predictions(
        targets,
        targets,
    )

    assert metrics.mse == 0.0
    assert metrics.mae == 0.0
    assert metrics.rmse == 0.0


def test_known_prediction_error() -> None:
    """Metrics should return correct values for known errors."""

    predictions = torch.tensor([
        [1.0],
        [2.0],
    ])

    targets = torch.tensor([
        [0.0],
        [0.0],
    ])

    metrics = evaluate_predictions(
        predictions,
        targets,
    )

    # Errors = [1, 2]
    # MSE = (1² + 2²) / 2 = 2.5
    # MAE = (1 + 2) / 2 = 1.5

    assert metrics.mse == pytest.approx(2.5)
    assert metrics.mae == pytest.approx(1.5)
    assert metrics.rmse == pytest.approx(2.5 ** 0.5)


def test_shape_mismatch_raises_error() -> None:
    """Different prediction/target shapes should be rejected."""

    predictions = torch.zeros(10, 1)
    targets = torch.zeros(20, 1)

    with pytest.raises(ValueError):
        evaluate_predictions(
            predictions,
            targets,
        )