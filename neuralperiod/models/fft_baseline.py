"""Classical FFT frequency-estimation baseline (no gradient training)."""

import torch

from neuralperiod.models.frequency_search import (
    estimate_frequency_fft,
    fit_sinusoid,
)
from neuralperiod.models.harmonic import HarmonicModel


class FFTHarmonic(HarmonicModel):
    """Harmonic model whose frequency comes from a zero-padded FFT.

    The benchmark runner calls ``fit`` instead of gradient training.
    Amplitude, phase and bias are the exact least-squares values for the
    estimated frequency.
    """

    def fit(
        self,
        x_train: torch.Tensor,
        y_train: torch.Tensor,
    ) -> None:
        """Estimate the frequency from training data and set all parameters."""

        x = x_train.detach().cpu().numpy().reshape(-1)
        y = y_train.detach().cpu().numpy().reshape(-1)

        fit = fit_sinusoid(x, y, estimate_frequency_fft(x, y))

        with torch.no_grad():
            self.frequency.fill_(fit.frequency)
            self.amplitude.fill_(fit.amplitude)
            self.phase.fill_(fit.phase)
            self.bias.fill_(fit.bias)
