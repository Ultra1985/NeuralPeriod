"""Tests for the FFT frequency-estimation benchmark baseline."""

import pytest

from neuralperiod.benchmark.config import BenchmarkConfig
from neuralperiod.benchmark.models import get_model_factory
from neuralperiod.benchmark.runner import BenchmarkRunner
from neuralperiod.data.periodic import sine_function


def test_fft_baseline_extrapolates_sine_without_training() -> None:
    result = BenchmarkRunner(
        BenchmarkConfig(epochs=1)
    ).run(
        model_factory=get_model_factory("fft"),
        model_name="fft",
        function=sine_function,
        dataset_name="sine",
    )

    assert result.extrapolation_metrics.mse < 1e-2


def test_fourier_mlp_runs_in_benchmark() -> None:
    result = BenchmarkRunner(
        BenchmarkConfig(epochs=5, train_points=32, test_points=32)
    ).run(
        model_factory=get_model_factory("fourier_mlp"),
        model_name="fourier_mlp",
        function=sine_function,
        dataset_name="sine",
    )

    assert result.training_metrics.mse >= 0
