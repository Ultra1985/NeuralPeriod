"""Result objects for NeuralPeriod benchmarks."""

from dataclasses import asdict, dataclass
from typing import Any

from neuralperiod.benchmark.config import BenchmarkConfig
from neuralperiod.evaluation.metrics import EvaluationMetrics


@dataclass(frozen=True)
class BenchmarkResult:
    """Structured result produced by a benchmark run."""

    model_name: str
    dataset_name: str

    config: BenchmarkConfig

    training_metrics: EvaluationMetrics
    extrapolation_metrics: EvaluationMetrics

    def to_dict(self) -> dict[str, Any]:
        """Convert the benchmark result into a serializable dictionary."""
        return asdict(self)