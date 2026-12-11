# NeuralPeriod
Exploring the limits of neural networks in learning and extrapolating periodic patterns through open research and reproducible experiments.
# NeuralPeriod 🧠〰️

**Train on cycles. Predict beyond them.**

NeuralPeriod is an open-source research project exploring how neural networks can learn periodic patterns and extrapolate them beyond the range of their training data.

## 🔍 The Problem

Neural networks are powerful function approximators and can learn complex patterns within their training distribution. However, learning a periodic function does not necessarily mean that a model will continue that pattern correctly outside the region it has seen.

For example, a neural network may be trained on:

```text
y = sin(x)

Training:      0 ≤ x ≤ 4π
Extrapolation: 4π < x ≤ 12π
```

Even if the model achieves very low error within the training interval, its predictions may deteriorate significantly when extrapolating beyond it.

The central question behind NeuralPeriod is:

> **How can neural networks learn periodic structure and reliably extrapolate it beyond their training distribution?**

## 🎯 Project Goal

NeuralPeriod aims to provide an open environment for experimenting with and comparing different approaches to periodic extrapolation.

Possible research directions include:

- Different neural network architectures
- Periodic activation functions
- Fourier feature representations
- SIREN-style networks
- Frequency-aware models
- Spectral loss functions
- Automatic period detection
- Multi-frequency signals
- Noisy periodic data
- Alternative optimization and training strategies

The goal is not to claim that the periodic extrapolation problem has been solved, but to make it easier to **experiment, reproduce results, compare approaches, and collaborate on new ideas**.

## 🧪 Initial Experiment

The first milestone is intentionally simple:

1. Generate a periodic function such as `sin(x)`.
2. Train a basic neural network on a limited interval.
3. Evaluate it far beyond the training interval.
4. Visualize where and how extrapolation fails.
5. Establish this as a baseline for future approaches.

From there, different models and techniques can be compared against the same baseline.

## 📊 Baseline Results

The first NeuralPeriod baseline uses a standard multilayer perceptron (MLP) trained on a sine wave.

The model is trained only on:

```text
0 ≤ x ≤ 4π
```

and evaluated on the unseen extrapolation interval:

```text
4π < x ≤ 12π
```

### Baseline Configuration

| Setting | Value |
| --- | --- |
| Model | Multilayer Perceptron (MLP) |
| Hidden Layers | 3 |
| Hidden Dimension | 128 |
| Activation | Tanh |
| Optimizer | Adam |
| Learning Rate | 0.001 |
| Training Epochs | 3000 |
| Random Seed | 42 |
| Training Samples | 256 |
| Extrapolation Samples | 512 |

### Results

| Metric | Training | Extrapolation |
| --- | ---: | ---: |
| MSE | 0.000036 | 4.019502 |
| MAE | 0.004393 | 1.811003 |
| RMSE | — | 2.004870 |

The baseline MLP achieves very low error within the training interval but performs substantially worse on the unseen extrapolation interval.

This demonstrates the central challenge explored by NeuralPeriod:

> **Accurately fitting a periodic function within the training range does not necessarily mean that a neural network has learned to extrapolate the underlying periodic structure.**

### Visualization

![Baseline MLP periodic extrapolation](results/baseline_mlp.png)

The visualization compares the true periodic function with the model's predictions. The training boundary separates the region observed during training from the unseen extrapolation region.

These measurements establish the initial NeuralPeriod baseline. Future architectures and techniques can be evaluated against the same experimental setup to determine whether they improve periodic extrapolation.

## 🔬 Model Comparison

## 🔬 Benchmark Suite Results

NeuralPeriod evaluates models using a standardized multi-seed periodic extrapolation protocol.

The current benchmark suite contains three periodic signals:

- Sine
- Cosine
- Multi-frequency: `sin(x) + 0.5 sin(2x)`

Each model is evaluated across five random seeds. Results are reported as mean ± standard deviation.

| Model | Dataset | Extrapolation MSE | Extrapolation MAE | Extrapolation RMSE |
| --- | --- | ---: | ---: | ---: |
| MLP | Sine | 4.098638 ± 0.870858 | 1.815512 ± 0.229716 | 2.011635 ± 0.227951 |
| MLP | Cosine | 10.995535 ± 4.085468 | 3.097786 ± 0.635936 | 3.252631 ± 0.644925 |
| MLP | Multi-frequency | 7.373196 ± 1.438033 | 2.509688 ± 0.280049 | 2.701191 ± 0.277066 |
| SIREN | Sine | **0.502372 ± 0.003616** | **0.636399 ± 0.002570** | **0.708777 ± 0.002553** |
| SIREN | Cosine | **0.504542 ± 0.004483** | **0.639031 ± 0.002898** | **0.710304 ± 0.003149** |
| SIREN | Multi-frequency | **0.627089 ± 0.001661** | **0.642516 ± 0.001667** | **0.791889 ± 0.001049** |

Under the current benchmark suite, SIREN consistently achieves substantially lower extrapolation error than the standard Tanh MLP across all three tested periodic signals.

SIREN also exhibits much lower variation across random seeds under these experimental conditions.

These results should not be interpreted as evidence that SIREN solves periodic extrapolation in general. The current suite contains a limited set of synthetic periodic functions, and broader evaluation across frequencies, amplitudes, phases, noise levels, extrapolation distances, and model families is still needed.

Machine-readable results for individual seeds and aggregate measurements are available in `results/benchmarks/`.
## 🤝 Contributing

NeuralPeriod is open to contributors interested in machine learning, neural networks, time-series modelling, signal processing, or experimental research.

You can contribute by:

- Implementing new models
- Adding activation functions
- Creating periodic datasets
- Improving evaluation metrics
- Reproducing research approaches
- Running and documenting experiments
- Adding visualizations
- Writing tests
- Improving documentation
- Proposing new research ideas

Both **positive and negative experimental results are valuable**. An approach that fails can still help others understand the problem better.

If you have an idea, open an **Issue** to discuss it or submit a **Pull Request** with your experiment.

## 🗺️ Roadmap

- [ ] Build a simple periodic dataset generator
- [ ] Implement a basic MLP baseline
- [ ] Visualize interpolation vs extrapolation
- [ ] Add standardized evaluation metrics
- [ ] Implement periodic activation baselines
- [ ] Experiment with Fourier features
- [ ] Add SIREN experiments
- [ ] Add multi-frequency datasets
- [ ] Create reproducible benchmark experiments
- [ ] Compare community-submitted approaches

## 🛠️ Technology

The initial implementation will use:

- Python
- PyTorch
- NumPy
- Matplotlib

Additional tools and approaches are welcome as the project evolves.

## 📜 License

This project is licensed under the MIT License. See the `LICENSE` file for details.

## ⭐ Get Involved

NeuralPeriod is at an early stage, which means this is a great time to contribute.

If you're interested in the problem:

- ⭐ Star the repository
- 🍴 Fork the project
- 💡 Open an issue with an idea
- 🧪 Run an experiment
- 🔧 Submit a pull request

---

**NeuralPeriod — Train on cycles. Predict beyond them.**
