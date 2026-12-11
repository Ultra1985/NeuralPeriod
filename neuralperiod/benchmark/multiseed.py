"""Multi-seed benchmark execution for NeuralPeriod."""

from dataclasses import replace

from neuralperiod.benchmark.aggregate import (
    AggregateBenchmarkResult,
    aggregate_results,
)
from neuralperiod.benchmark.config import BenchmarkConfig
from neuralperiod.benchmark.result import BenchmarkResult
from neuralperiod.benchmark.runner import (
    BenchmarkRunner,
    ModelFactory,
    PeriodicFunction,
)


class MultiSeedBenchmarkRunner:
    """Run the same benchmark across multiple random seeds."""

    def __init__(
        self,
        config: BenchmarkConfig | None = None,
        seeds: tuple[int, ...] = (1, 2, 3, 4, 5),
        device: str = "cpu",
    ) -> None:
        if not seeds:
            raise ValueError(
                "seeds must contain at least one seed"
            )

        self.config = config or BenchmarkConfig()
        self.seeds = seeds
        self.device = device

    def run(
        self,
        model_factory: ModelFactory,
        model_name: str,
        function: PeriodicFunction,
        dataset_name: str,
    ) -> tuple[
        list[BenchmarkResult],
        AggregateBenchmarkResult,
    ]:
        """Run a benchmark for every configured seed."""

        results: list[BenchmarkResult] = []

        for seed in self.seeds:
            seed_config = replace(
                self.config,
                seed=seed,
            )

            runner = BenchmarkRunner(
                config=seed_config,
                device=self.device,
            )

            result = runner.run(
                model_factory=model_factory,
                model_name=model_name,
                function=function,
                dataset_name=dataset_name,
            )

            results.append(result)

        aggregate = aggregate_results(results)

        return results, aggregate