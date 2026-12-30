"""Observation-only estimator. No scene, simulator, truth or storage dependency."""

from dataclasses import dataclass, field
from math import erf, exp, pi, sqrt
from typing import Protocol

import numpy as np

from . import baseband, jpda, ukf


def _array(value, shape):
    result = np.array(value, dtype=float, copy=True)
    if result.shape != shape or not np.isfinite(result).all():
        raise ValueError(f"expected finite array with shape {shape}")
    result.setflags(write=False)
    return result


def _probabilities(value, shape):
    result = _array(value, shape)
    if (result < 0).any() or not np.allclose(result.sum(axis=-1), 1, rtol=0, atol=1e-9):
        raise ValueError("each probability row must be nonnegative and sum to one")
    return result


@dataclass(frozen=True)
class TargetBelief:
    track_id: str
    mean: np.ndarray  # ENU position and velocity
    covariance: np.ndarray
    mode_probabilities: np.ndarray = field(default_factory=lambda: np.ones(1))
    existence_prob: float = 1.0

    def __post_init__(self):
        if not self.track_id or not 0 <= self.existence_prob <= 1:
            raise ValueError("expected a track ID and existence probability in [0, 1]")
        cov = _array(self.covariance, (6, 6))
        if not np.allclose(cov, cov.T) or np.linalg.eigvalsh(cov)[0] < -1e-9:
            raise ValueError("covariance must be symmetric positive semidefinite")
        p = _probabilities(self.mode_probabilities, (len(self.mode_probabilities),))
        object.__setattr__(self, "mean", _array(self.mean, (6,)))
        object.__setattr__(self, "covariance", cov)
        object.__setattr__(self, "mode_probabilities", p)


@dataclass(frozen=True)
class RadarCalibration:
    std: tuple[float, float, float]  # range (m), azimuth and elevation (rad)
    detection_probability: float
    false_alarms_per_scan: float
    false_alarm_max_range_m: float
    likelihood: np.ndarray | None = None  # rows in mode_names order, columns are receiver outcomes
    no_signal_class: int | None = None
    iq: baseband.IqLikelihood | None = None

    def __post_init__(self):
        std = _array(self.std, (3,))
        if (std < 0).any() or not 0 <= self.detection_probability <= 1:
            raise ValueError("invalid noise or detection probability")
        object.__setattr__(self, "std", tuple(std))
        if not (0 <= self.false_alarms_per_scan < np.inf and 0 < self.false_alarm_max_range_m < np.inf):
            raise ValueError("invalid clutter calibration")
        if self.iq is not None and self.likelihood is not None:
            raise ValueError("choose one of I/Q and categorical calibration")
        if self.likelihood is not None:
            shape = np.shape(self.likelihood)
            if len(shape) != 2 or min(shape) < 1:
                raise ValueError("expected a nonempty observation likelihood matrix")
            object.__setattr__(self, "likelihood", _probabilities(self.likelihood, shape))
        silent = self.no_signal_class
        if silent is not None and (type(silent) is not int or self.likelihood is None
                                   or not 0 <= silent < self.likelihood.shape[1]):
            raise ValueError("no_signal_class must index a likelihood column")

    def log_evidence(self, returns, mode_count):
        # Evidence relative to clutter. I/Q uses the noise-only reference,
        # categorical sensors use a uniform background, missing evidence is neutral.
        result = np.zeros((len(returns), mode_count))
        for j, measurement in enumerate(returns):
            if self.iq is not None:
                samples = measurement.iq
                if samples is None or not measurement.signal_sampled or measurement.signal_class is not None:
                    raise ValueError("I/Q receiver expected samples without a class")
                result[j] = self.iq.log_ratios(samples, measurement.iq_sample_rate_hz)
                continue
            if self.likelihood is None:
                continue
            if getattr(measurement, "iq_sample_rate_hz", None) is not None:
                raise ValueError("cannot treat an I/Q block as a categorical observation")
            label = measurement.signal_class
            if self.no_signal_class is not None:
                if label == self.no_signal_class:
                    raise ValueError("no_signal_class is reserved for silent measurements")
                if label is None and measurement.signal_sampled:
                    label = self.no_signal_class
            if label is not None:
                n = self.likelihood.shape[1]
                if not 0 <= label < n:
                    raise ValueError("signal class outside calibration")
                with np.errstate(divide="ignore"):
                    result[j] = np.log(self.likelihood[:, label] * n)
        result.setflags(write=False)
        return result


@dataclass(frozen=True)
class FrameBelief:
    episode_id: int
    tick: int
    platform_id: int
    sensor_id: int
    tracks: tuple[TargetBelief, ...]
    association: np.ndarray | None  # columns: unmatched, return 0, return 1, ...
    iq_log_ratios: np.ndarray | None = None  # rows follow the shuffled returns

    @property
    def iq_probabilities(self):
        """Single-block mode probabilities under a uniform prior, before association."""
        if self.iq_log_ratios is None:
            return None
        return baseband.probabilities(self.iq_log_ratios)


@dataclass(frozen=True)
class BeliefStep:
    tick: int
    tracks: tuple[TargetBelief, ...]
    frames: tuple[FrameBelief, ...]


class BeliefEstimator(Protocol):
    def reset(self, dt: float) -> None: ...
    def update(self, obs: dict) -> BeliefStep: ...


class UkfJpdaEstimator:
    """Fixed set of initialized tracks, with conditional mode and existence beliefs."""

    def __init__(self, priors, radars, *, mode_names=("unknown",), transition=None,
                 acceleration_psd=1.0, gate_squared=16.0):
        self.priors = tuple(priors)
        self.radars = dict(radars)
        self.mode_names = tuple(mode_names)
        k = len(self.mode_names)
        if not k or len(set(self.mode_names)) != k:
            raise ValueError("mode names must be unique")
        if not self.priors or len({t.track_id for t in self.priors}) != len(self.priors):
            raise ValueError("provide tracks with unique IDs")
        if any(len(t.mode_probabilities) != k for t in self.priors):
            raise ValueError("mode prior size differs from mode_names")
        if any(r.likelihood is not None and len(r.likelihood) != k for r in self.radars.values()):
            raise ValueError("mode likelihood row count differs from mode_names")
        if any(r.iq is not None for r in self.radars.values()) and self.mode_names != baseband.MODES:
            raise ValueError("I/Q calibration requires the five baseband modes in order")
        if not (0 <= acceleration_psd < np.inf and 0 < gate_squared < np.inf):
            raise ValueError("invalid acceleration PSD or gate")
        self.transition = _probabilities(np.eye(k) if transition is None else transition, (k, k))
        self.acceleration_psd = acceleration_psd
        self.gate_squared = gate_squared
        # Three-dimensional chi-square gate probability.
        probability = (erf(sqrt(gate_squared / 2))
                       - sqrt(gate_squared) * sqrt(2 / pi) * exp(-gate_squared / 2))
        # Retain a finite miss hypothesis even if a very wide gate rounds to 1.
        self.gate_probability = min(max(probability, 0.0), 1.0 - 1e-12)
        self._dt = None

    def reset(self, dt):
        if not 0 < dt < np.inf:
            raise ValueError("dt must be positive and finite")
        self._dt = dt
        self._tick = 0
        self._episode = None
        self._tracks = self.priors

    def _predict(self, tracks, ticks):
        if ticks == 0:
            return tracks
        transition = np.linalg.matrix_power(self.transition, ticks)
        predicted = []
        for track in tracks:
            mean, cov = ukf.predict(track.mean, track.covariance, ticks * self._dt,
                                    self.acceleration_psd)
            modes = track.mode_probabilities @ transition
            predicted.append(TargetBelief(track.track_id, mean, cov, modes, track.existence_prob))
        return tuple(predicted)

    def _observe(self, tracks, frame):
        radar = self.radars[(frame.platform_id, frame.sensor_id)]
        returns = frame.measurements
        z = np.array([(m.range_m, m.azimuth_rad, m.elevation_rad) for m in returns]).reshape(-1, 3)
        if not np.isfinite(z).all():
            raise ValueError("non-finite measurement")
        origin = _array(frame.origin_m, (3,))
        rotation = _array(frame.sensor_to_enu, (3, 3))
        pd = radar.detection_probability
        inside = pd * self.gate_probability
        # Density in (range, azimuth, elevation), including the angular Jacobian.
        clutter = radar.false_alarms_per_scan * np.cos(z[:, 2]) / (4 * pi * radar.false_alarm_max_range_m)
        clutter[z[:, 0] > radar.false_alarm_max_range_m] = 0.0
        log_clutter = np.log(np.maximum(clutter, 1e-15))
        log_evidence = radar.log_evidence(returns, len(self.mode_names))

        log_odds = np.full((len(tracks), len(returns)), -np.inf)
        projected = []
        for i, track in enumerate(tracks):
            expected, innovation, gain = ukf.project(
                track.mean, track.covariance, origin, rotation, radar.std
            )
            residual, distance, log_pdf = ukf.innovations(z, expected, innovation)
            r = track.existence_prob
            unmatched = 1 - r * inside
            # Marginalize over modes for JPDA. Keep the conditional posterior
            # for each possible hit so that we apply the mode prior exactly once.
            with np.errstate(divide="ignore"):
                joint = log_evidence + np.log(track.mode_probabilities)
            log_factor = np.logaddexp.reduce(joint, axis=1)
            valid = (distance <= self.gate_squared) & np.isfinite(log_factor)
            conditional = np.zeros_like(joint)
            conditional[valid] = np.exp(joint[valid] - log_factor[valid, None])
            if r * pd > 0:
                log_odds[i, valid] = (np.log(r * pd / unmatched) + log_pdf[valid]
                                      + log_factor[valid] - log_clutter[valid])
            projected.append((innovation, gain, residual, conditional, r * (1 - inside) / unmatched))

        beta = jpda.marginals(log_odds)
        updated = []
        for track, probabilities, prediction in zip(tracks, beta, projected):
            innovation, gain, residual, conditional, exists_if_missed = prediction
            miss_mass = probabilities[0] * exists_if_missed
            hits = probabilities[1:]
            existence = float(np.clip(miss_mass + hits.sum(), 0, 1))
            if existence == 0 or not hits.any():
                mean, cov, modes = track.mean, track.covariance, track.mode_probabilities
            else:
                # Condition the motion and mode mixture on track existence.
                mean, cov = ukf.correct(track.mean, track.covariance, gain, innovation,
                                        residual, hits / existence)
                modes = miss_mass * track.mode_probabilities + hits @ conditional
                modes /= modes.sum()
            updated.append(TargetBelief(track.track_id, mean, cov, modes, existence))
        beta.setflags(write=False)
        return tuple(updated), beta, log_evidence if radar.iq is not None else None

    def update(self, obs):
        """Consume a complete non-overlapping interval, including its prediction-only tail."""
        if self._dt is None:
            raise RuntimeError("reset the estimator before the first decision")
        end = obs["tick"]
        if end <= self._tick or not np.isclose(obs["time"], end * self._dt, rtol=1e-12):
            raise ValueError("decision time must advance on the configured clock")
        tick, tracks, episode = self._tick, self._tracks, self._episode
        results = []
        seen = set()
        for frame in obs["frames"]:
            key = (frame.tick, frame.platform_id, frame.sensor_id)
            if (frame.tick <= self._tick or not tick <= frame.tick <= end or key in seen
                    or not np.isclose(frame.time, frame.tick * self._dt, rtol=1e-12)):
                raise ValueError("duplicate or out-of-order frame")
            seen.add(key)
            if episode is not None and frame.episode_id != episode:
                raise ValueError("reset the estimator for a new episode")
            episode = frame.episode_id
            tracks = self._predict(tracks, frame.tick - tick)
            tick = frame.tick
            association = iq_log_ratios = None
            if frame.sampled:
                tracks, association, iq_log_ratios = self._observe(tracks, frame)
            results.append(FrameBelief(episode, tick, frame.platform_id, frame.sensor_id,
                                       tracks, association, iq_log_ratios))
        tracks = self._predict(tracks, end - tick)
        self._tick, self._tracks, self._episode = end, tracks, episode
        return BeliefStep(end, tracks, tuple(results))
