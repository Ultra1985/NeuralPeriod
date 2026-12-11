# Contributing to NeuralPeriod

Thank you for your interest in contributing to NeuralPeriod.

NeuralPeriod is an open-source research project exploring how neural networks learn and extrapolate periodic patterns beyond their training distribution.

Contributions can include new models, datasets, experiments, evaluation methods, tests, documentation, visualizations, bug fixes, and reproducibility improvements.

## Ways to Contribute

You can contribute by:

- Implementing new neural network architectures
- Adding periodic activation functions
- Adding new periodic datasets
- Improving evaluation metrics
- Reproducing published approaches
- Adding experiment configurations
- Improving visualizations
- Writing or improving tests
- Fixing bugs
- Improving documentation
- Reporting reproducibility issues
- Proposing new research directions

Negative experimental results are also valuable when they are documented clearly and reproducibly.

## Development Setup

Fork the repository on GitHub and clone your fork:

```bash
git clone https://github.com/YOUR_USERNAME/NeuralPeriod.git
cd NeuralPeriod
```

Create a virtual environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Install NeuralPeriod and its development dependencies:

```bash
python3 -m pip install -e ".[dev]"
```

Run the test suite:

```bash
pytest -v
```

All existing tests should pass before you begin making changes.

## Create a Branch

Do not work directly on `main`.

Create a descriptive branch:

```bash
git switch -c feature/your-feature-name
```

Examples:

```text
feature/siren-baseline
feature/fourier-features
dataset/noisy-periodic
metric/frequency-error
docs/improve-benchmark-guide
fix/dataset-validation
```

## Running the Baseline

The current baseline experiment can be reproduced with:

```bash
python3 -m experiments.baseline_mlp
```

The experiment trains a standard MLP on a limited periodic interval and evaluates its performance beyond the training distribution.

Generated results are stored in:

```text
results/
```

## Experiment Contributions

When contributing a new model or experimental approach, clearly document:

- Model or method
- Dataset
- Training interval
- Extrapolation interval
- Number of training samples
- Number of evaluation samples
- Optimizer
- Learning rate
- Number of epochs
- Random seed
- Evaluation metrics
- Results

Whenever possible, compare your approach against the existing baseline using the same experimental conditions.

## Reproducibility

Experiments should be reproducible whenever possible.

Set random seeds for libraries used by your experiment.

For example:

```python
import random
import numpy as np
import torch

SEED = 42

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
```

Avoid reporting results from a single undocumented run.

## Testing

Before submitting a pull request, run:

```bash
pytest -v
```

New functionality should include tests when appropriate.

A pull request should not intentionally break existing tests.

GitHub Actions will also run the automated test suite when a pull request is opened against `main`.

## Commit Messages

Use short, descriptive commit messages.

Examples:

```text
feat: add SIREN baseline
feat: implement Fourier feature encoding
test: add dataset validation tests
fix: correct extrapolation interval
docs: improve experiment documentation
```

Avoid unclear messages such as:

```text
update
changes
fixed stuff
final
```

## Pull Requests

Before opening a pull request:

1. Make sure your branch is up to date.
2. Run the complete test suite.
3. Verify that your experiment runs successfully.
4. Document relevant experimental results.
5. Keep the pull request focused on one clear contribution.

Your pull request should explain:

- What you changed
- Why you changed it
- How it was tested
- Experimental results, when applicable

## Research Integrity

Do not modify or selectively report results to make a model appear better.

Unexpected and negative results are welcome.

If an experiment does not improve the baseline, document the result rather than hiding it. Understanding failed approaches is part of the purpose of NeuralPeriod.

## Questions and Ideas

If you have an idea but are unsure how to implement it, open a GitHub Issue describing the approach.

For larger changes, discussing the idea in an Issue before implementation is recommended.

## License

By contributing to NeuralPeriod, you agree that your contributions will be distributed under the project's MIT License.

---

Thank you for helping improve NeuralPeriod.