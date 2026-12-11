"""Tests for NeuralPeriod multi-seed benchmarking."""

import pytest

from neuralperiod.benchmark.config import BenchmarkConfig
from neuralperiod.benchmark.multiseed import (
    MultiSeedBenchmarkRunner,
)
from neuralperiod.data.periodic import sine_function
from neuralperiod.models.mlp import MLP


def make_small_mlp() -> MLP:
    """Create a small model for fast tests."""

    return MLP(
        hidden_dim=8,
        hidden_layers=1,
    )


def test_multiseed_runner_runs_every_seed() -> None:
    """Runner should produce one result for every seed."""

    config = BenchmarkConfig(
        train_points=16,
        test_points=16,
        epochs=5,
    )

    runner = MultiSeedBenchmarkRunner(
        config=config,
        seeds=(1, 2, 3),
    )

    results, aggregate = runner.run(
        model_factory=make_small_mlp,
        model_name="TestMLP",
        function=sine_function,
        dataset_name="sine",
    )

    assert len(results) == 3

    assert [
        result.config.seed
        for result in results
    ] == [1, 2, 3]

    assert aggregate.seeds == (1, 2, 3)

    assert aggregate.model_name == "TestMLP"
    assert aggregate.dataset_name == "sine"


def test_multiseed_runner_is_reproducible() -> None:
    """Repeating the benchmark should reproduce results."""

    config = BenchmarkConfig(
        train_points=16,
        test_points=16,
        epochs=5,
    )

    runner = MultiSeedBenchmarkRunner(
        config=config,
        seeds=(1, 2),
    )

    first_results, first_aggregate = runner.run(
        model_factory=make_small_mlp,
        model_name="TestMLP",
        function=sine_function,
        dataset_name="sine",
    )

    second_results, second_aggregate = runner.run(
        model_factory=make_small_mlp,
        model_name="TestMLP",
        function=sine_function,
        dataset_name="sine",
    )

    assert (
        first_results[0].extrapolation_metrics.mse
        == second_results[0].extrapolation_metrics.mse
    )

    assert (
        first_aggregate.extrapolation_metrics.mse.mean
        == second_aggregate.extrapolation_metrics.mse.mean
    )


def test_multiseed_runner_rejects_empty_seeds() -> None:
    """At least one random seed must be supplied."""

    with pytest.raises(ValueError):
        MultiSeedBenchmarkRunner(
            seeds=(),
        )