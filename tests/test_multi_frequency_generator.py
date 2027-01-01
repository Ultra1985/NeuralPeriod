"""Tests for the general multi-frequency signal generator."""

import numpy as np
import pytest

from neuralperiod.data.periodic import (
    make_multi_frequency_function,
    multi_frequency_function,
)


def test_matches_existing_two_component_signal() -> None:
    x = np.linspace(0, 10, 50)
    function = make_multi_frequency_function((1.0, 0.5), (1.0, 2.0))

    np.testing.assert_allclose(function(x), multi_frequency_function(x))


def test_supports_phases_and_three_components() -> None:
    x = np.linspace(0, 10, 50)
    function = make_multi_frequency_function(
        (1.0, 2.0, 3.0), (1.0, 2.0, 3.0), (0.1, 0.2, 0.3)
    )
    expected = sum(
        a * np.sin(w * x + p)
        for a, w, p in zip((1, 2, 3), (1, 2, 3), (0.1, 0.2, 0.3))
    )

    np.testing.assert_allclose(function(x), expected)


@pytest.mark.parametrize(
    "args",
    [
        ((), ()),
        ((1.0,), (1.0, 2.0)),
        ((1.0,), (1.0,), (0.0, 0.0)),
        ((1.0,), (0.0,)),
    ],
)
def test_invalid_components_rejected(args) -> None:
    with pytest.raises(ValueError):
        make_multi_frequency_function(*args)
