"""Model registry for NeuralPeriod benchmarks."""

from neuralperiod.benchmark.runner import ModelFactory
from neuralperiod.models.mlp import MLP
from neuralperiod.models.siren import SIREN


def make_mlp() -> MLP:
    """Create the standard NeuralPeriod MLP baseline."""

    return MLP(
        input_dim=1,
        hidden_dim=128,
        hidden_layers=3,
        output_dim=1,
    )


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


MODELS: dict[str, ModelFactory] = {
    "mlp": make_mlp,
    "siren": make_siren,
}


def get_model_factory(
    name: str,
) -> ModelFactory:
    """Return the model factory registered under a model name."""

    try:
        return MODELS[name]
    except KeyError as error:
        available = ", ".join(sorted(MODELS))

        raise ValueError(
            f"Unknown model '{name}'. "
            f"Available models: {available}"
        ) from error


def list_models() -> tuple[str, ...]:
    """Return the names of all registered benchmark models."""

    return tuple(MODELS.keys())