"""Observation-only estimator. No scene, simulator, truth or storage dependency."""

from dataclasses import dataclass, field, replace
from math import atan2, erf, exp, hypot, pi, sqrt

import numpy as np

from . import baseband, jpda, ukf
from .validation import finite_array, probability_rows, validate_frames, validated_motion


@dataclass(frozen=True)
class TargetBelief:
    track_id: str
    mean: np.ndarray  # ENU position and velocity
    covariance: np.ndarray
    mode_probabilities: np.ndarray = field(default_factory=lambda: np.ones(1))
    existence_prob: float = 1.0

    def __post_init__(self):
        mean, cov = validated_motion(self.track_id, self.mean, self.covariance, self.existence_prob)
        p = probability_rows(self.mode_probabilities, (len(self.mode_probabilities),))
        object.__setattr__(self, "mean", mean)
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
    radial_velocity_std_mps: float | None = None

    def __post_init__(self):
        std = finite_array(self.std, (3,))
        if (std < 0).any() or not 0 <= self.detection_probability <= 1:
            raise ValueError("invalid noise or detection probability")
        object.__setattr__(self, "std", tuple(std))
        if self.radial_velocity_std_mps is not None and not 0 < self.radial_velocity_std_mps < np.inf:
            raise ValueError("radial velocity uncertainty must be positive and finite")
        if not (0 <= self.false_alarms_per_scan < np.inf and 0 < self.false_alarm_max_range_m < np.inf):
            raise ValueError("invalid clutter calibration")
        if self.iq is not None and self.likelihood is not None:
            raise ValueError("choose one of I/Q and categorical calibration")
        if self.likelihood is not None:
            shape = np.shape(self.likelihood)
            if len(shape) != 2 or min(shape) < 1:
                raise ValueError("expected a nonempty observation likelihood matrix")
            object.__setattr__(self, "likelihood", probability_rows(self.likelihood, shape))
        silent = self.no_signal_class
        if silent is not None and (type(silent) is not int or self.likelihood is None
                                   or not 0 <= silent < self.likelihood.shape[1]):
            raise ValueError("no_signal_class must index a likelihood column")

    def _log_evidence(self, returns):
        # Evidence relative to clutter. I/Q uses the noise-only reference,
        # categorical sensors use a uniform background, missing evidence is neutral.
        if self.iq is None and self.likelihood is None:
            return None
        mode_count = len(baseband.MODES) if self.iq is not None else len(self.likelihood)
        result = np.zeros((len(returns), mode_count))
        for j, measurement in enumerate(returns):
            if self.iq is not None:
                samples = measurement.iq
                if samples is None or not measurement.signal_sampled or measurement.signal_class is not None:
                    raise ValueError("I/Q receiver expected samples without a class")
                result[j] = self.iq.log_ratios(samples, measurement.iq_sample_rate_hz)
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


def _beam_coverage(beam, track, origin, rotation):
    """Approximate mean two-way gain over the predicted position distribution."""
    if beam is None:
        return 1.
    # Positive weights (1/4 at the mean, 1/8 per offset) reproduce position covariance.
    root = 2 * np.linalg.cholesky(ukf.positive_definite(track.covariance[:3, :3])).T
    offsets = np.vstack((np.zeros(3), root, -root))
    local = (track.mean[:3] + offsets - origin) @ rotation
    coverage = 0.
    for i, (x, y, z) in enumerate(local):
        # Bartlett resolves only the forward hemisphere, even with a finite back lobe.
        if x <= 0 or not beam.min_range_m <= hypot(x, y, z) <= beam.max_range_m:
            continue
        power = beam.relative_power(atan2(y, x), atan2(z, hypot(x, y)))
        coverage += power * (.25 if i == 0 else .125)
    return coverage if coverage > 1e-12 else 0.


class UkfJpdaFilter:
    """Shared prediction and association for motion-only and joint estimators."""

    def __init__(self, priors, radars, *, acceleration_psd, gate_squared):
        self.priors = tuple(priors)
        self.radars = dict(radars)
        if not self.priors or len({t.track_id for t in self.priors}) != len(self.priors):
            raise ValueError("provide tracks with unique IDs")
        if not (0 <= acceleration_psd < np.inf and 0 < gate_squared < np.inf):
            raise ValueError("invalid acceleration PSD or gate")
        self.acceleration_psd = acceleration_psd
        self.gate_squared = gate_squared
        # Three-dimensional chi-square gate probability.
        probability = (erf(sqrt(gate_squared / 2))
                       - sqrt(gate_squared) * sqrt(2 / pi) * exp(-gate_squared / 2))
        # Retain a finite miss hypothesis even if a very wide gate rounds to 1.
        self.gate_probability = min(max(probability, 0.0), 1.0 - 1e-12)
        half_gate = gate_squared / 2
        self.doppler_gate_probability = min(1 - exp(-half_gate) * (1 + half_gate), 1 - 1e-12)

    def _predict(self, tracks, ticks, dt, transition):
        if ticks == 0:
            return tracks
        if transition is not None and len(transition) == 1:
            transition = None  # The sole mode always has unit probability.
        if transition is not None and ticks != 1:
            transition = np.linalg.matrix_power(transition, ticks)
        predicted = []
        for track in tracks:
            mean, cov = ukf.predict(track.mean, track.covariance, ticks * dt,
                                    self.acceleration_psd)
            if transition is None:
                predicted.append(replace(track, mean=mean, covariance=cov))
            else:
                predicted.append(replace(track, mean=mean, covariance=cov,
                                         mode_probabilities=track.mode_probabilities @ transition))
        return tuple(predicted)

    def _observe(self, tracks, frame, *, motion_only):
        radar = self.radars[(frame.platform_id, frame.sensor_id)]
        returns = frame.measurements
        z = np.array([(m.range_m, m.azimuth_rad, m.elevation_rad) for m in returns]).reshape(-1, 3)
        std = radar.std
        velocity_period = platform_velocity = None
        gate_probability = self.gate_probability
        if radar.radial_velocity_std_mps is not None:
            velocity_period = getattr(frame, "velocity_period_mps", None)
            if velocity_period is None or not 0 < velocity_period < np.inf:
                raise ValueError("Doppler calibration requires a pulse-Doppler frame")
            platform_velocity = finite_array(frame.platform_velocity_mps, (3,))
            rates = np.asarray([m.radial_velocity_mps for m in returns], dtype=float)
            z = np.column_stack((z, rates))
            std = (*std, radar.radial_velocity_std_mps)
            gate_probability = self.doppler_gate_probability
        if not np.isfinite(z).all():
            raise ValueError("non-finite measurement")
        origin = finite_array(frame.origin_m, (3,))
        rotation = finite_array(frame.sensor_to_enu, (3, 3))
        beam = getattr(frame, "beam", None)
        # Density in (range, azimuth, elevation), including the angular Jacobian.
        clutter = radar.false_alarms_per_scan * np.cos(z[:, 2]) / (4 * pi * radar.false_alarm_max_range_m)
        clutter[z[:, 0] > radar.false_alarm_max_range_m] = 0.0
        if velocity_period is not None:
            clutter /= velocity_period
        log_clutter = np.log(np.maximum(clutter, 1e-15))
        log_evidence = None if motion_only else radar._log_evidence(returns)

        log_odds = np.full((len(tracks), len(returns)), -np.inf)
        projected = []
        coverages = [_beam_coverage(beam, track, origin, rotation) for track in tracks]
        for i, track in enumerate(tracks):
            r = track.existence_prob
            pd = radar.detection_probability * coverages[i]
            unmatched = 1 - r * pd * gate_probability
            if not len(returns) or r * pd == 0:
                projected.append(None)
                continue
            expected, innovation, gain = ukf.project(
                track.mean, track.covariance, origin, rotation, std, platform_velocity
            )
            residual, distance, log_pdf = ukf.innovations(z, expected, innovation, velocity_period)
            valid = distance <= self.gate_squared
            conditional = None
            if log_evidence is not None:
                # Marginalize the mode prior once, only for a calibrated side channel.
                with np.errstate(divide="ignore"):
                    joint = log_evidence + np.log(track.mode_probabilities)
                log_factor = np.logaddexp.reduce(joint, axis=1)
                valid &= np.isfinite(log_factor)
                conditional = np.zeros_like(joint)
                conditional[valid] = np.exp(joint[valid] - log_factor[valid, None])
                log_pdf = log_pdf + log_factor
            log_odds[i, valid] = np.log(r * pd / unmatched) + log_pdf[valid] - log_clutter[valid]
            projected.append((innovation, gain, residual, conditional))

        beta = jpda.marginals(log_odds)
        updated = []
        for track, probabilities, prediction, coverage in zip(tracks, beta, projected, coverages):
            if coverage == 0:
                updated.append(track)
                continue
            r = track.existence_prob
            inside = radar.detection_probability * coverage * gate_probability
            exists_if_missed = r * (1 - inside) / (1 - r * inside)
            miss_mass = probabilities[0] * exists_if_missed
            hits = probabilities[1:]
            existence = float(np.clip(miss_mass + hits.sum(), 0, 1))
            fields = {"last_update_tick": frame.tick} if motion_only else {}
            mean, cov = track.mean, track.covariance
            if prediction is not None and existence > 0 and hits.any():
                innovation, gain, residual, conditional = prediction
                mean, cov = ukf.correct(track.mean, track.covariance, gain, innovation,
                                        residual, hits / existence)
                if conditional is not None:
                    modes = miss_mass * track.mode_probabilities + hits @ conditional
                    fields["mode_probabilities"] = modes / modes.sum()
            updated.append(replace(track, mean=mean, covariance=cov,
                                   existence_prob=existence, **fields))
        beta.setflags(write=False)
        return tuple(updated), beta, log_evidence if radar.iq is not None else None

    def _filter_interval(self, tracks, frames, start, end, dt, *, transition=None, history=None):
        """Advance validated frames. Motion tracks carry timestamps and no mode state."""
        tick = start
        for frame in frames:
            tracks = self._predict(tracks, frame.tick - tick, dt, transition)
            tick = frame.tick
            association = iq_log_ratios = None
            if frame.sampled:
                tracks, association, iq_log_ratios = self._observe(
                    tracks, frame, motion_only=transition is None,
                )
            if history is not None:
                history.append(FrameBelief(frame.episode_id, tick, frame.platform_id, frame.sensor_id,
                                           tracks, association, iq_log_ratios))
        return self._predict(tracks, end - tick, dt, transition)


class UkfJpdaEstimator(UkfJpdaFilter):
    """Fixed set of initialized tracks, with conditional mode and existence beliefs."""

    def __init__(self, priors, radars, *, mode_names=("unknown",), transition=None,
                 acceleration_psd=1.0, gate_squared=16.0):
        super().__init__(priors, radars, acceleration_psd=acceleration_psd, gate_squared=gate_squared)
        self.mode_names = tuple(mode_names)
        k = len(self.mode_names)
        if not k or len(set(self.mode_names)) != k:
            raise ValueError("mode names must be unique")
        if any(len(t.mode_probabilities) != k for t in self.priors):
            raise ValueError("mode prior size differs from mode_names")
        if any(r.likelihood is not None and len(r.likelihood) != k for r in self.radars.values()):
            raise ValueError("mode likelihood row count differs from mode_names")
        if any(r.iq is not None for r in self.radars.values()) and self.mode_names != baseband.MODES:
            raise ValueError("I/Q calibration requires the five baseband modes in order")
        self.transition = probability_rows(np.eye(k) if transition is None else transition, (k, k))
        self._dt = None

    def reset(self, dt):
        if not 0 < dt < np.inf:
            raise ValueError("dt must be positive and finite")
        self._dt = dt
        self._tick = 0
        self._episode = None
        self._tracks = self.priors

    def update(self, obs):
        """Consume a complete non-overlapping interval, including its prediction-only tail."""
        if self._dt is None:
            raise RuntimeError("reset the estimator before the first decision")
        end = obs["tick"]
        if end <= self._tick or not np.isclose(obs["time"], end * self._dt, rtol=1e-12):
            raise ValueError("decision time must advance on the configured clock")
        frames = tuple(obs["frames"])
        episode = validate_frames(frames, "sensor_id", self._tick, end, self._dt, self._episode)
        history = []
        tracks = self._filter_interval(self._tracks, frames, self._tick, end, self._dt,
                                       transition=self.transition, history=history)
        self._tick, self._tracks, self._episode = end, tracks, episode
        return BeliefStep(end, tracks, tuple(history))
