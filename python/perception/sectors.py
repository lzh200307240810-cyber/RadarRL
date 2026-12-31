"""Amplitude comparison on one level, co-located ring of directional receivers."""

from dataclasses import dataclass
from itertools import groupby
from math import atan2, sqrt

import numpy as np

from .baseband import SAMPLES
from .signals import AoA, SignalEvidence, SignalObservation, SignalPerception, SignalRegion
from .validation import finite_array


@dataclass(frozen=True, kw_only=True)
class _SectorSample(SignalObservation):
    axis: np.ndarray
    snr: float
    noise_per_gain: float


def _bearing(samples):
    # For a cosine-squared power pattern, sqrt(excess power / gain) is a
    # projection of the same unknown horizontal field onto each illuminated axis.
    lit = [s for s in samples if s.snr > 6 / sqrt(SAMPLES)]
    if len(lit) < 2:
        return None
    axes = np.array([s.axis[:2] for s in lit])
    signal = np.array([s.snr * s.noise_per_gain for s in lit])
    # First-order variance of the noise-subtracted RMS amplitude under complex AWGN.
    variance = np.array([s.noise_per_gain * (1 + 2 * s.snr) / (4 * SAMPLES * s.snr)
                         for s in lit])
    weights = 1 / np.sqrt(variance)
    design = axes * weights[:, None]
    field, _, rank, _ = np.linalg.lstsq(design, np.sqrt(signal) * weights, rcond=1e-6)
    if rank < 2:
        return None
    # Reject incompatible power patterns, including strong opposite sectors.
    for sample in samples:
        expected = max(0., sample.axis[:2] @ field) ** 2 / sample.noise_per_gain
        if abs(expected - sample.snr) > 6 * sqrt((1 + 2 * expected) / SAMPLES):
            return None
    x, y = field
    gradient = np.array([-y, x]) / (x*x + y*y)
    std = sqrt(gradient @ np.linalg.solve(design.T @ design, gradient))
    return AoA(atan2(y, x), None, std)


class SectorPerception(SignalPerception):
    """One dominant emitter per band. All selected sectors share one posterior."""

    def __init__(self, signal_id, channel_id, receivers):
        super().__init__([SignalRegion(signal_id, channel_id)], receivers)
        if not receivers or len({platform for platform, _ in receivers}) != 1:
            raise ValueError("sector calibration requires receivers on one platform")
        self.channel_id = channel_id

    def observe(self, frame, *, aoa=None):
        if aoa is not None or frame.channel_id != self.channel_id or frame.boresight_enu is None:
            raise ValueError("expected a directional receiver frame on the configured band")
        axis = finite_array(frame.boresight_enu, (3,))
        if abs(axis[2]) > 1e-8:
            raise ValueError("azimuth-only comparison requires horizontal boresights")
        key = (frame.platform_id, frame.receiver_id)
        if key not in self.receivers:
            raise ValueError(f"missing sector calibration for {key}")
        rx = self.receivers[key]
        iq = frame.iq
        ratios = rx.log_ratios(iq, frame.iq_sample_rate_hz)
        power = np.mean(np.abs(np.asarray(iq, dtype=complex)) ** 2)
        gain = 10. ** (frame.peak_gain_dbi / 10.)
        if gain <= 0:
            raise ValueError("sector peak gain must be positive")
        return _SectorSample(frame.episode_id, frame.tick, frame.time, *key, frame.channel_id,
                             log_ratios=ratios, axis=axis, snr=power / rx.noise_power - 1,
                             noise_per_gain=rx.noise_power / gain)

    def fuse(self, observations):
        result = []
        for tick, group in groupby(observations, key=lambda s: s.tick):
            samples = sorted(group, key=lambda s: s.receiver_id)
            if any(not isinstance(s, _SectorSample) for s in samples):
                raise ValueError("sector fusion requires raw receiver frames")
            # Shared waveform and fading invalidate independent likelihood multiplication.
            best = max(samples, key=lambda s: s.snr)
            if len(samples) < len(self.receivers) and best.snr <= 6 / sqrt(SAMPLES):
                continue  # A silent subset may simply be looking away.
            result.append(SignalEvidence(self.signal_ids[0], tick, _bearing(samples),
                                         best.log_ratios))
        return tuple(result)
