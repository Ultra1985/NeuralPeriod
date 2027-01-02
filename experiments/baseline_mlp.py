"""Baseline MLP experiment for periodic extrapolation."""

import random

import numpy as np
import torch

from neuralperiod.data.periodic import generate_periodic_dataset
from neuralperiod.evaluation.metrics import evaluate_predictions
from neuralperiod.models.mlp import MLP
from neuralperiod.training.trainer import train_model
from neuralperiod.visualization.plots import plot_extrapolation


SEED = 42


def set_seed(seed: int) -> None:
    """Set random seeds for reproducible experiments."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def main() -> None:
    """Run the baseline periodic extrapolation experiment."""

    set_seed(SEED)

    print("\nNeuralPeriod — Baseline MLP")
    print("=" * 50)

    # 1. Generate the periodic dataset.
    dataset = generate_periodic_dataset()

    print(f"Training samples: {len(dataset.x_train)}")
    print(f"Extrapolation samples: {len(dataset.x_test)}")

    # 2. Create our standard MLP baseline.
    model = MLP(
        hidden_dim=128,
        hidden_layers=3,
    )

    parameter_count = sum(
        parameter.numel()
        for parameter in model.parameters()
        if parameter.requires_grad
    )

    print(f"Trainable parameters: {parameter_count:,}")

    # 3. Train only on the training interval.
    training_result = train_model(
        model=model,
        x_train=dataset.x_train,
        y_train=dataset.y_train,
        epochs=3000,
        learning_rate=1e-3,
    )

    print(
        f"Final training loss: "
        f"{training_result.losses[-1]:.6f}"
    )

    # 4. Switch from training to evaluation.
    model.eval()

    with torch.no_grad():
        train_predictions = model(dataset.x_train)
        test_predictions = model(dataset.x_test)

    # 5. Measure performance on data the model saw.
    training_metrics = evaluate_predictions(
        train_predictions,
        dataset.y_train,
    )

    # 6. Measure performance outside the training range.
    extrapolation_metrics = evaluate_predictions(
        test_predictions,
        dataset.y_test,
    )

    print("\nResults")
    print("-" * 50)

    print(f"Training MSE:       {training_metrics.mse:.6f}")
    print(f"Training MAE:       {training_metrics.mae:.6f}")

    print(
        f"Extrapolation MSE:  "
        f"{extrapolation_metrics.mse:.6f}"
    )

    print(
        f"Extrapolation MAE:  "
        f"{extrapolation_metrics.mae:.6f}"
    )

    print(
        f"Extrapolation RMSE: "
        f"{extrapolation_metrics.rmse:.6f}"
    )

    # 7. Save a visual comparison.
    plot_extrapolation(
        x_train=dataset.x_train,
        y_train=dataset.y_train,
        x_test=dataset.x_test,
        y_test=dataset.y_test,
        predictions=test_predictions,
        output_path="results/baseline_mlp.png",
    )

    print(
        "\nVisualization saved to "
        "results/baseline_mlp.png"
    )


if __name__ == "__main__":
    main()
