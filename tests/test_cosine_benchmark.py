"""Cosine extrapolation benchmark uses the same protocol as the sine baseline."""

from neuralperiod.benchmark.config import BenchmarkConfig
from neuralperiod.benchmark.datasets import get_dataset_function
from neuralperiod.benchmark.models import get_model_factory
from neuralperiod.benchmark.runner import BenchmarkRunner


def run(dataset: str):
    config = BenchmarkConfig(epochs=5, train_points=32, test_points=32)

    return BenchmarkRunner(config).run(
        model_factory=get_model_factory("mlp"),
        model_name="mlp",
        function=get_dataset_function(dataset),
        dataset_name=dataset,
    )


def test_cosine_uses_same_protocol_as_sine() -> None:
    cosine, sine = run("cosine"), run("sine")

    assert cosine.config == sine.config
    assert cosine.dataset_name == "cosine"
    assert cosine.extrapolation_metrics.mse >= 0
