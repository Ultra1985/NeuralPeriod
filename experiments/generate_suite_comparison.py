"""Generate a cross-dataset NeuralPeriod benchmark comparison."""

from pathlib import Path

from neuralperiod.benchmark.storage import load_benchmark_result


MODELS = (
    "mlp",
    "siren",
)

DATASETS = (
    "sine",
    "cosine",
    "multi_frequency",
)


def format_metric(metric: dict) -> str:
    """Format benchmark mean and standard deviation."""

    return (
        f"{metric['mean']:.6f} "
        f"± {metric['std']:.6f}"
    )


def main() -> None:
    """Generate the benchmark-suite comparison report."""

    rows: list[str] = []

    for model_name in MODELS:
        for dataset_name in DATASETS:
            path = Path(
                "results/benchmarks"
            ) / model_name / dataset_name / "aggregate.json"

            result = load_benchmark_result(path)

            mse = result[
                "extrapolation_metrics"
            ]["mse"]

            mae = result[
                "extrapolation_metrics"
            ]["mae"]

            rmse = result[
                "extrapolation_metrics"
            ]["rmse"]

            rows.append(
                "| "
                f"{model_name.upper()} | "
                f"{dataset_name} | "
                f"{format_metric(mse)} | "
                f"{format_metric(mae)} | "
                f"{format_metric(rmse)} |"
            )

    table = "\n".join([
        "| Model | Dataset | Extrapolation MSE | "
        "Extrapolation MAE | Extrapolation RMSE |",
        "| --- | --- | ---: | ---: | ---: |",
        *rows,
    ])

    report = (
        "# NeuralPeriod Benchmark Suite\n\n"
        "Results are reported as mean ± standard deviation "
        "across five random seeds.\n\n"
        f"{table}\n"
    )

    output_path = Path(
        "results/benchmarks/SUITE_COMPARISON.md"
    )

    output_path.write_text(
        report,
        encoding="utf-8",
    )

    print(report)

    print(
        f"Comparison saved to: {output_path}"
    )


if __name__ == "__main__":
    main()