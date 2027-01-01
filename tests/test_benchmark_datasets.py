"""Tests for the NeuralPeriod benchmark dataset registry."""

import pytest

from neuralperiod.benchmark.datasets import (
    get_dataset_function,
    list_datasets,
)
from neuralperiod.data.periodic import (
    cosine_function,
    multi_frequency_function,
    sine_function,
)


def test_registered_datasets() -> None:
    """All standard periodic datasets should be registered."""

    datasets = list_datasets()

    assert "sine" in datasets
    assert "cosine" in datasets
    assert "multi_frequency" in datasets


def test_get_sine_dataset() -> None:
    """Sine should resolve to the correct function."""

    assert get_dataset_function("sine") is sine_function


def test_get_cosine_dataset() -> None:
    """Cosine should resolve to the correct function."""

    assert get_dataset_function("cosine") is cosine_function


def test_get_multi_frequency_dataset() -> None:
    """Multi-frequency should resolve correctly."""

    assert (
        get_dataset_function("multi_frequency")
        is multi_frequency_function
    )


def test_unknown_dataset_rejected() -> None:
    """Unknown benchmark datasets should raise a clear error."""

    with pytest.raises(
        ValueError,
        match="Unknown dataset",
    ):
        get_dataset_function("does_not_exist")
        

def test_three_frequency_dataset_registered() -> None:
    assert "three_frequency" in list_datasets()
