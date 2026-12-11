"""Storage utilities for NeuralPeriod benchmark results."""

import json
from pathlib import Path

from neuralperiod.benchmark.aggregate import AggregateBenchmarkResult
from neuralperiod.benchmark.result import BenchmarkResult


def save_benchmark_result(
    result: BenchmarkResult,
    output_path: str | Path,
) -> Path:
    """Save a single benchmark result as formatted JSON."""

    path = Path(output_path)

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with path.open(
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            result.to_dict(),
            file,
            indent=2,
        )

    return path


def load_benchmark_result(
    input_path: str | Path,
) -> dict:
    """Load a previously saved benchmark JSON file."""

    path = Path(input_path)

    with path.open(
        "r",
        encoding="utf-8",
    ) as file:
        return json.load(file)


def save_aggregate_result(
    result: AggregateBenchmarkResult,
    output_path: str | Path,
) -> Path:
    """Save a multi-seed aggregate result as formatted JSON."""

    path = Path(output_path)

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with path.open(
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            result.to_dict(),
            file,
            indent=2,
        )

    return path