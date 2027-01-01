"""SIREN baseline reports the same metrics as the MLP baseline."""

from neuralperiod.benchmark.config import BenchmarkConfig
from neuralperiod.benchmark.models import get_model_factory
from neuralperiod.benchmark.runner import BenchmarkRunner
from neuralperiod.data.periodic import sine_function


def test_siren_reports_mse_mae_rmse_for_train_and_extrapolation() -> None:
    result = BenchmarkRunner(
        BenchmarkConfig(epochs=5, train_points=32, test_points=32)
    ).run(
        model_factory=get_model_factory("siren"),
        model_name="siren",
        function=sine_function,
        dataset_name="sine",
    )

    for metrics in (result.training_metrics, result.extrapolation_metrics):
        assert metrics.mse >= 0
        assert metrics.mae >= 0
        assert metrics.rmse >= 0
