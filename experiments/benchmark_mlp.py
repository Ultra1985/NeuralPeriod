"""Run the standard NeuralPeriod MLP benchmark."""

from neuralperiod.benchmark.config import BenchmarkConfig
from neuralperiod.benchmark.runner import BenchmarkRunner
from neuralperiod.benchmark.storage import save_benchmark_result
from neuralperiod.data.periodic import sine_function
from neuralperiod.models.mlp import MLP


def make_mlp() -> MLP:
    """Create the standard NeuralPeriod MLP baseline."""

    return MLP(
        hidden_dim=128,
        hidden_layers=3,
    )


def main() -> None:
    """Run and save the standard MLP benchmark."""

    config = BenchmarkConfig()

    runner = BenchmarkRunner(
        config=config,
    )

    print("\nNeuralPeriod Benchmark — MLP / Sine")
    print("=" * 50)

    result = runner.run(
        model_factory=make_mlp,
        model_name="MLP",
        function=sine_function,
        dataset_name="sine",
    )

    print("\nTraining Metrics")
    print("-" * 50)
    print(f"MSE:  {result.training_metrics.mse:.6f}")
    print(f"MAE:  {result.training_metrics.mae:.6f}")
    print(f"RMSE: {result.training_metrics.rmse:.6f}")

    print("\nExtrapolation Metrics")
    print("-" * 50)
    print(f"MSE:  {result.extrapolation_metrics.mse:.6f}")
    print(f"MAE:  {result.extrapolation_metrics.mae:.6f}")
    print(f"RMSE: {result.extrapolation_metrics.rmse:.6f}")

    output_path = (
        "results/benchmarks/"
        f"mlp_sine_seed{config.seed}.json"
    )

    saved_path = save_benchmark_result(
        result,
        output_path,
    )

    print(f"\nResult saved to: {saved_path}")


if __name__ == "__main__":
    main()