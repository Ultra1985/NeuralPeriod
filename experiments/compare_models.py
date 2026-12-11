"""Compare saved NeuralPeriod benchmark results."""

from pathlib import Path

from neuralperiod.benchmark.comparison import (
    build_comparison_table,
    load_aggregate_results,
)


def main() -> None:
    """Compare MLP and SIREN benchmark results."""

    paths = [
        "results/benchmarks/mlp/sine/aggregate.json",
        "results/benchmarks/siren/sine/aggregate.json",
    ]

    results = load_aggregate_results(paths)

    table = build_comparison_table(results)

    report = (
        "# NeuralPeriod Benchmark Comparison\n\n"
        "All models are evaluated using the standardized "
        "NeuralPeriod periodic extrapolation protocol.\n\n"
        "Results are reported as mean ± standard deviation "
        "across multiple random seeds.\n\n"
        f"{table}\n"
    )

    output_path = Path(
        "results/benchmarks/COMPARISON.md"
    )

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    output_path.write_text(
        report,
        encoding="utf-8",
    )

    print("\nNeuralPeriod Benchmark Comparison\n")
    print(table)

    print(
        f"\nComparison saved to: {output_path}"
    )


if __name__ == "__main__":
    main()