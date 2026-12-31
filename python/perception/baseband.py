"""Observation-only likelihood for the synthetic pulsed baseband experiment."""

from dataclasses import dataclass

import numpy as np


MODES = ("standby", "vs", "rws", "tws", "stt")
SAMPLES = 256
SAMPLE_RATE_HZ = 25_600


def mode_transition():
    """Default Markov prior per simulation tick, in MODES order."""
    n = len(MODES)
    transition = np.full((n, n), 0.002 / (n - 1))
    np.fill_diagonal(transition, 0.998)
    return transition


def _reference(width, starts):
    """Known receiver calibration. One period, normalized to unit energy."""
    u = (np.arange(width) + .5) / width - .5
    pulse = np.cos(np.pi * u) * np.exp(.5j * np.pi * width * u**2)
    template = np.zeros(SAMPLES, dtype=complex)
    for start in starts:
        template[start:start + width] = pulse
    return template / np.linalg.norm(template)


# These ideal references do not depend on the emitter schedule, seed or ID.
_MATCHED = np.fft.fft([
    _reference(4, range(0, SAMPLES, 16)),
    _reference(8, [0, 28, 64, 92, 128, 156, 192, 220]),
    _reference(8, [0, 28, 64, 92, 128, 156, 188, 204]),
    _reference(8, [0, 16, 32, 48, 128, 144, 160, 176]),
], axis=1).conj()


def probabilities(log_ratios):
    """Normalize likelihoods under uniform mode priors, independently per block."""
    weights = np.exp(log_ratios - np.max(log_ratios, axis=-1, keepdims=True))
    return weights / weights.sum(axis=-1, keepdims=True)


@dataclass(frozen=True)
class IqLikelihood:
    signal_power: float = 0.1
    noise_power: float = 1.0

    def __post_init__(self):
        limits = np.finfo(np.float32)
        if not (0 <= self.signal_power <= limits.max and
                limits.tiny <= self.noise_power <= limits.max):
            raise ValueError("invalid I/Q calibration powers")

    def log_ratios(self, iq, sample_rate_hz):
        """log p(iq | mode) / p(iq | noise) in MODES order, before any HMM prior."""
        samples = np.asarray(iq)
        if (sample_rate_hz != SAMPLE_RATE_HZ or samples.shape != (SAMPLES,)
                or not np.iscomplexobj(samples) or not np.isfinite(samples).all()):
            raise ValueError("expected a finite 256-sample complex block at 25600 Hz")
        # Correlate with every circular shift. Integrate over an unknown
        # complex Gaussian block gain, then average over the uniform delay.
        correlation = np.fft.ifft(_MATCHED * np.fft.fft(samples), axis=1)
        snr = SAMPLES * self.signal_power / self.noise_power
        energy = np.abs(correlation)**2 / self.noise_power
        scores = (snr / (1 + snr)) * energy - np.log1p(snr)
        active = np.logaddexp.reduce(scores, axis=1) - np.log(SAMPLES)
        return np.concatenate(([0.0], active))  # Standby and clutter are noise only.
