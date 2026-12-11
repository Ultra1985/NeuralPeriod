"""Run the complete NeuralPeriod benchmark suite."""

from neuralperiod.benchmark.config import BenchmarkConfig
from neuralperiod.benchmark.suite import BenchmarkSuite


MODELS = (
    "mlp",
    "siren",
)

DATASETS = (
    "sine",
    "cosine",
    "multi_frequency",
)

SEEDS = (
    1,
    2,
    3,
    4,
    5,
)


def main() -> None:
    """Run all registered benchmark combinations."""

    config = BenchmarkConfig()

    suite = BenchmarkSuite(
        config=config,
        seeds=SEEDS,
        output_directory="results/benchmarks",
    )

    print("\nNeuralPeriod Benchmark Suite")
    print("=" * 50)

    print(f"Models:   {', '.join(MODELS)}")
    print(f"Datasets: {', '.join(DATASETS)}")
    print(f"Seeds:    {SEEDS}")

    total_runs = (
        len(MODELS)
        * len(DATASETS)
        * len(SEEDS)
    )

    print(f"Total runs: {total_runs}")
    print("=" * 50)

    results = suite.run(
        model_names=MODELS,
        dataset_names=DATASETS,
    )

    print("\nBenchmark Suite Complete")
    print("=" * 50)

    for result in results:
        mse = (
            result.aggregate
            .extrapolation_metrics
            .mse
        )

        print(
            f"{result.model_name:8s} "
            f"| {result.dataset_name:16s} "
            f"| MSE: {mse.mean:.6f} "
            f"± {mse.std:.6f}"
        )

    print(
        "\nResults saved to results/benchmarks/"
    )


if __name__ == "__main__":
    main()