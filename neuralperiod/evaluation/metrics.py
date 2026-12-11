"""Evaluation metrics for NeuralPeriod experiments."""

from dataclasses import dataclass

import torch


@dataclass
class EvaluationMetrics:
    """Collection of regression evaluation metrics."""

    mse: float
    mae: float
    rmse: float


def evaluate_predictions(
    predictions: torch.Tensor,
    targets: torch.Tensor,
) -> EvaluationMetrics:
    """Calculate regression errors between predictions and targets."""

    if predictions.shape != targets.shape:
        raise ValueError(
            "predictions and targets must have the same shape"
        )

    predictions = predictions.detach().cpu()
    targets = targets.detach().cpu()

    error = predictions - targets

    mse = torch.mean(error ** 2).item()
    mae = torch.mean(torch.abs(error)).item()
    rmse = mse ** 0.5

    return EvaluationMetrics(
        mse=mse,
        mae=mae,
        rmse=rmse,
    )