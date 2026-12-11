"""Tests for the NeuralPeriod benchmark suite."""

import pytest

from neuralperiod.benchmark.config import BenchmarkConfig
from neuralperiod.benchmark.suite import BenchmarkSuite


def test_suite_runs_model_dataset_combinations(
    tmp_path,
) -> None:
    """Suite should run every requested combination."""

    config = BenchmarkConfig(
        train_points=16,
        test_points=16,
        epochs=5,
    )

    suite = BenchmarkSuite(
        config=config,
        seeds=(1,),
        output_directory=tmp_path,
    )

    results = suite.run(
        model_names=("mlp", "siren"),
        dataset_names=("sine", "cosine"),
    )

    assert len(results) == 4

    combinations = {
        (result.model_name, result.dataset_name)
        for result in results
    }

    assert combinations == {
        ("mlp", "sine"),
        ("mlp", "cosine"),
        ("siren", "sine"),
        ("siren", "cosine"),
    }


def test_suite_saves_results(
    tmp_path,
) -> None:
    """Suite should save individual and aggregate results."""

    config = BenchmarkConfig(
        train_points=16,
        test_points=16,
        epochs=5,
    )

    suite = BenchmarkSuite(
        config=config,
        seeds=(1,),
        output_directory=tmp_path,
    )

    suite.run(
        model_names=("mlp",),
        dataset_names=("sine",),
    )

    assert (
        tmp_path
        / "mlp"
        / "sine"
        / "seed_1.json"
    ).exists()

    assert (
        tmp_path
        / "mlp"
        / "sine"
        / "aggregate.json"
    ).exists()


def test_suite_rejects_empty_models(
    tmp_path,
) -> None:
    """Suite should require at least one model."""

    suite = BenchmarkSuite(
        output_directory=tmp_path,
    )

    with pytest.raises(ValueError):
        suite.run(
            model_names=(),
            dataset_names=("sine",),
        )


def test_suite_rejects_empty_datasets(
    tmp_path,
) -> None:
    """Suite should require at least one dataset."""

    suite = BenchmarkSuite(
        output_directory=tmp_path,
    )

    with pytest.raises(ValueError):
        suite.run(
            model_names=("mlp",),
            dataset_names=(),
        )