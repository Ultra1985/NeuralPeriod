"""Tests for the NeuralPeriod benchmark runner."""

from neuralperiod.benchmark.config import BenchmarkConfig
from neuralperiod.benchmark.runner import BenchmarkRunner
from neuralperiod.data.periodic import sine_function
from neuralperiod.models.mlp import MLP


def make_small_mlp() -> MLP:
    """Create a small MLP suitable for fast benchmark tests."""

    return MLP(
        hidden_dim=16,
        hidden_layers=1,
    )


def test_benchmark_runner_returns_result() -> None:
    """Runner should return structured benchmark results."""

    config = BenchmarkConfig(
        train_points=32,
        test_points=32,
        epochs=10,
        learning_rate=1e-3,
        seed=42,
    )

    runner = BenchmarkRunner(config=config)

    result = runner.run(
        model_factory=make_small_mlp,
        model_name="TestMLP",
        function=sine_function,
        dataset_name="sine",
    )

    assert result.model_name == "TestMLP"
    assert result.dataset_name == "sine"

    assert result.config == config

    assert result.training_metrics.mse >= 0
    assert result.extrapolation_metrics.mse >= 0


def test_benchmark_runner_is_reproducible() -> None:
    """Identical benchmark runs should produce identical results."""

    config = BenchmarkConfig(
        train_points=32,
        test_points=32,
        epochs=10,
        learning_rate=1e-3,
        seed=42,
    )

    runner = BenchmarkRunner(config=config)

    result_one = runner.run(
        model_factory=make_small_mlp,
        model_name="MLP",
        function=sine_function,
        dataset_name="sine",
    )

    result_two = runner.run(
        model_factory=make_small_mlp,
        model_name="MLP",
        function=sine_function,
        dataset_name="sine",
    )

    assert (
        result_one.training_metrics.mse
        == result_two.training_metrics.mse
    )

    assert (
        result_one.extrapolation_metrics.mse
        == result_two.extrapolation_metrics.mse
    )