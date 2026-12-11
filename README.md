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
