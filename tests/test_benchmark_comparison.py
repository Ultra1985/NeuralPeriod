"""Tests for NeuralPeriod benchmark comparisons."""

import pytest

from neuralperiod.benchmark.comparison import (
    build_comparison_table,
    format_metric,
)


def test_format_metric() -> None:
    """Metrics should use mean ± standard deviation."""

    metric = {
        "mean": 1.234567,
        "std": 0.123456,
    }

    formatted = format_metric(metric)

    assert formatted == "1.234567 ± 0.123456"


def test_build_comparison_table() -> None:
    """Comparison should produce a Markdown table."""

    results = [
        {
            "model_name": "MLP",
            "dataset_name": "sine",
            "extrapolation_metrics": {
                "mse": {
                    "mean": 4.0,
                    "std": 0.5,
                },
                "mae": {
                    "mean": 1.5,
                    "std": 0.2,
                },
                "rmse": {
                    "mean": 2.0,
                    "std": 0.1,
                },
            },
        }
    ]

    table = build_comparison_table(results)

    assert "MLP" in table
    assert "sine" in table
    assert "4.000000 ± 0.500000" in table


def test_empty_comparison_rejected() -> None:
    """Comparison should reject empty input."""

    with pytest.raises(ValueError):
        build_comparison_table([])
