"""Training utilities for NeuralPeriod."""

from dataclasses import dataclass

import torch
from torch import nn
from torch.optim import Adam


@dataclass
class TrainingResult:
    """Stores information produced during training."""

    losses: list[float]


def train_model(
    model: nn.Module,
    x_train: torch.Tensor,
    y_train: torch.Tensor,
    epochs: int = 3000,
    learning_rate: float = 1e-3,
    device: str = "cpu",
) -> TrainingResult:
    """
    Train a neural network using mean squared error.

    Parameters
    ----------
    model:
        Neural network to train.
    x_train:
        Training input values.
    y_train:
        Expected target values.
    epochs:
        Number of complete optimization iterations.
    learning_rate:
        Controls the size of each optimizer update.
    device:
        Device used for training, such as CPU or CUDA.

    Returns
    -------
    TrainingResult
        Training loss history.
    """

    model = model.to(device)
    x_train = x_train.to(device)
    y_train = y_train.to(device)

    optimizer = Adam(
        model.parameters(),
        lr=learning_rate,
    )

    loss_function = nn.MSELoss()

    losses: list[float] = []

    model.train()

    for epoch in range(epochs):

        optimizer.zero_grad()

        predictions = model(x_train)

        loss = loss_function(
            predictions,
            y_train,
        )

        loss.backward()

        optimizer.step()

        losses.append(loss.item())

        if epoch % 500 == 0:
            print(
                f"Epoch {epoch:4d}/{epochs} "
                f"| Loss: {loss.item():.6f}"
            )

    return TrainingResult(losses=losses)