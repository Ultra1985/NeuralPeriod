"""Run the NeuralPeriod SIREN benchmark across multiple seeds."""

from pathlib import Path

from neuralperiod.benchmark.config import BenchmarkConfig
from neuralperiod.benchmark.multiseed import MultiSeedBenchmarkRunner
from neuralperiod.benchmark.storage import (
    save_aggregate_result,
    save_benchmark_result,
)
from neuralperiod.data.periodic import sine_function
from neuralperiod.models.siren import SIREN


SEEDS = (1, 2, 3, 4, 5)


def make_siren() -> SIREN:
    """Create the standard NeuralPeriod SIREN baseline."""

    return SIREN(
        input_dim=1,
        hidden_dim=128,
        hidden_layers=3,
        output_dim=1,
        first_omega_0=30.0,
        hidden_omega_0=30.0,
    )


def main() -> None:
    """Run SIREN across multiple random seeds."""

    config = BenchmarkConfig()

    runner = MultiSeedBenchmarkRunner(
        config=config,
        seeds=SEEDS,
    )

    print("\nNeuralPeriod Multi-Seed Benchmark")
    print("Model: SIREN")
    print("Dataset: sine")
    print("=" * 50)

    results, aggregate = runner.run(
        model_factory=make_siren,
        model_name="SIREN",
        function=sine_function,
        dataset_name="sine",
    )

    output_directory = Path(
        "results/benchmarks/siren/sine"
    )

    for result in results:
        seed = result.config.seed

        save_benchmark_result(
            result,
            output_directory / f"seed_{seed}.json",
        )

    save_aggregate_result(
        aggregate,
        output_directory / "aggregate.json",
    )

    print("\nExtrapolation Results")
    print("-" * 50)

    print(
        "MSE:  "
        f"{aggregate.extrapolation_metrics.mse.mean:.6f}"
        " ± "
        f"{aggregate.extrapolation_metrics.mse.std:.6f}"
    )

    print(
        "MAE:  "
        f"{aggregate.extrapolation_metrics.mae.mean:.6f}"
        " ± "
        f"{aggregate.extrapolation_metrics.mae.std:.6f}"
    )

    print(
        "RMSE: "
        f"{aggregate.extrapolation_metrics.rmse.mean:.6f}"
        " ± "
        f"{aggregate.extrapolation_metrics.rmse.std:.6f}"
    )

    print(
        "\nResults saved to: "
        f"{output_directory}"
    )


if __name__ == "__main__":
    main()