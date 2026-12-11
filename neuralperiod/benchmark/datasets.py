"""Dataset registry for NeuralPeriod benchmarks."""

from collections.abc import Callable

import numpy as np

from neuralperiod.data.periodic import (
    cosine_function,
    multi_frequency_function,
    sine_function,
)


PeriodicFunction = Callable[[np.ndarray], np.ndarray]


DATASETS: dict[str, PeriodicFunction] = {
    "sine": sine_function,
    "cosine": cosine_function,
    "multi_frequency": multi_frequency_function,
}


def get_dataset_function(
    name: str,
) -> PeriodicFunction:
    """Return a periodic function registered under a dataset name."""

    try:
        return DATASETS[name]
    except KeyError as error:
        available = ", ".join(sorted(DATASETS))

        raise ValueError(
            f"Unknown dataset '{name}'. "
            f"Available datasets: {available}"
        ) from error


def list_datasets() -> tuple[str, ...]:
    """Return the names of all registered benchmark datasets."""

    return tuple(DATASETS.keys())
