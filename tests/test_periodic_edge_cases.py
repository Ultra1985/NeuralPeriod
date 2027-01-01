"""Edge-case tests for periodic dataset generation."""

import numpy as np
import pytest
import torch

from neuralperiod.data.periodic import generate_periodic_dataset


def test_single_sample_per_split() -> None:
    data = generate_periodic_dataset(train_points=1, test_points=1)

    assert data.x_train.shape == (1, 1)
    assert data.x_test.shape == (1, 1)
    assert data.x_train.item() == 0.0  # linspace with one point is the start


def test_negative_range_is_supported() -> None:
    data = generate_periodic_dataset(
        train_start=-4.0, train_end=-1.0, test_end=2.0
    )

    assert data.x_train.min() == pytest.approx(-4.0)
    assert data.x_test.max() == pytest.approx(2.0)
    torch.testing.assert_close(data.y_train, torch.sin(data.x_train))


def test_intervals_touch_at_boundary() -> None:
    data = generate_periodic_dataset(train_end=3.0, test_end=9.0)

    assert data.x_train[-1].item() == pytest.approx(3.0)
    assert data.x_test[0].item() == pytest.approx(3.0)


def test_high_frequency_signal_stays_bounded_and_finite() -> None:
    data = generate_periodic_dataset(
        function=lambda x: np.sin(500 * x), train_points=64
    )

    assert torch.isfinite(data.y_train).all()
    assert data.y_train.abs().max() <= 1.0


@pytest.mark.parametrize("field", ["x_train", "y_train", "x_test", "y_test"])
def test_all_tensors_are_float32_column_vectors(field) -> None:
    tensor = getattr(
        generate_periodic_dataset(train_points=7, test_points=5), field
    )

    assert tensor.dtype == torch.float32
    assert tensor.ndim == 2 and tensor.shape[1] == 1


@pytest.mark.parametrize(
    "kwargs",
    [
        {"train_end": 0.0},  # equals train_start
        {"test_end": 4 * np.pi},  # equals train_end
        {"train_points": 0},
        {"test_points": -1},
        {"noise_std": float("nan")},
        {"noise_std": float("inf")},
    ],
)
def test_invalid_parameters_raise(kwargs) -> None:
    with pytest.raises(ValueError):
        generate_periodic_dataset(**kwargs)
