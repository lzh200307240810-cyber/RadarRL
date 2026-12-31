"""Stateless receiver processing and association in a common ENU frame."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from math import atan2, cos, hypot, isfinite, pi, sin, sqrt
from typing import Protocol

import numpy as np

from .baseband import MODES
from .validation import finite_array


class IqEvidence(Protocol):
    """One relative log likelihood per mode, before applying any prior."""

    def log_ratios(self, iq: np.ndarray, sample_rate_hz: float) -> np.ndarray: ...


def _direction(azimuth, elevation):
    if not isfinite(azimuth) or not -pi / 2 <= elevation <= pi / 2:
        raise ValueError("expected finite ENU angles and elevation in [-pi/2, pi/2]")
    return np.array([cos(elevation) * cos(azimuth), cos(elevation) * sin(azimuth),
                     sin(elevation)])


@dataclass(frozen=True)
class AoA:
    """Measured ENU bearing. A horizontal-only estimate has no elevation."""

    azimuth_rad: float
    elevation_rad: float | None
    std_rad: float

    def __post_init__(self):
        _direction(self.azimuth_rad, 0. if self.elevation_rad is None else self.elevation_rad)
        if not 0 < self.std_rad < np.inf:
            raise ValueError("AoA standard deviation must be positive and finite")

    @property
    def direction(self):
        # For azimuth-only features this represents a horizontal unit vector.
        return _direction(self.azimuth_rad, 0. if self.elevation_rad is None else self.elevation_rad)


@dataclass(frozen=True)
class SignalObservation:
    """One calibrated measurement. Device identity is used only before fusion."""

    episode_id: int
    tick: int
    time: float
    platform_id: int
    receiver_id: int
    channel_id: int
    aoa: AoA | None = None
    log_ratios: np.ndarray | None = None

    def __post_init__(self):
        if self.aoa is None and self.log_ratios is None:
            raise ValueError("a signal observation needs AoA or mode evidence")
        if self.log_ratios is not None:
            ratios = finite_array(self.log_ratios, (len(MODES),))
            object.__setattr__(self, "log_ratios", ratios)


@dataclass(frozen=True)
class SignalRegion:
    """A named observable region, independent of receiver and simulator entity IDs."""

    signal_id: str
    channel_id: int
    center_rad: tuple[float, float] | None = None  # ENU azimuth, elevation
    half_angle_rad: float | None = None

    def __post_init__(self):
        if not self.signal_id:
            raise ValueError("a signal region needs a name")
        if self.center_rad is None:
            if self.half_angle_rad is not None:
                raise ValueError("an angular gate needs a center")
        else:
            _direction(*self.center_rad)
            if self.half_angle_rad is None or not 0 < self.half_angle_rad < pi / 2:
                raise ValueError("angular gate half-angle must be in (0, pi/2)")


@dataclass(frozen=True)
class SignalEvidence:
    """One update per global region and tick. No raw samples or receiver IDs."""

    signal_id: str
    tick: int
    aoa: AoA | None
    log_ratios: np.ndarray | None


def _fuse_angles(angles):
    if not angles:
        return None
    if len(angles) == 1 and -pi <= angles[0].azimuth_rad <= pi:
        return angles[0]
    # Relative precisions avoid overflow for very small standard deviations.
    scale = min(a.std_rad for a in angles)
    weights = np.array([(scale / a.std_rad) ** 2 for a in angles])
    x, y, z = weights @ np.array([a.direction for a in angles])
    elevation = None if all(a.elevation_rad is None for a in angles) else atan2(z, hypot(x, y))
    return AoA(atan2(y, x), elevation, scale / sqrt(weights.sum()))


class SignalPerception:
    """Calibrate samples, then combine conditionally independent observations."""

    def __init__(self, regions: Sequence[SignalRegion],
                 receivers: Mapping[tuple[int, int], IqEvidence] | None = None):
        regions = tuple(regions)
        self.signal_ids = tuple(r.signal_id for r in regions)
        if len(set(self.signal_ids)) != len(self.signal_ids):
            raise ValueError("signal region names must be unique")
        self.receivers = dict(receivers or {})
        self._gates = defaultdict(list)
        for region in regions:
            axis = limit = None
            if region.center_rad is not None:
                axis = _direction(*region.center_rad)
                limit = cos(region.half_angle_rad)
            self._gates[region.channel_id].append((region.signal_id, axis, limit))

    def _associate(self, observation):
        direction = observation.aoa.direction if observation.aoa is not None else None
        match = None
        for name, axis, limit in self._gates.get(observation.channel_id, ()):
            if (axis is None) != (direction is None):
                continue
            if axis is not None and axis @ direction < limit:
                continue
            if match is not None:
                return None  # Ambiguous evidence must never update multiple regions.
            match = name
        return match

    def observe(self, frame, *, aoa: AoA | None = None) -> SignalObservation:
        """Pair the measured bearing, if available, with this block's evidence."""
        key = (frame.platform_id, frame.receiver_id)
        if key not in self.receivers:
            raise ValueError(f"missing receiver calibration for {key}")
        ratios = self.receivers[key].log_ratios(frame.iq, frame.iq_sample_rate_hz)
        return SignalObservation(frame.episode_id, frame.tick, frame.time, *key,
                                 frame.channel_id, aoa=aoa, log_ratios=ratios)

    def fuse(self, observations: Sequence[SignalObservation]) -> tuple[SignalEvidence, ...]:
        groups = defaultdict(list)
        for obs in observations:
            name = self._associate(obs)
            if name is not None:
                groups[obs.tick, name].append(obs)

        result = []
        for (tick, signal_id), group in sorted(groups.items()):
            group.sort(key=lambda obs: (obs.platform_id, obs.receiver_id))
            angles = [obs.aoa for obs in group if obs.aoa is not None]
            ratios = [obs.log_ratios for obs in group if obs.log_ratios is not None]
            joint = ratios[0] if ratios else None
            if len(ratios) > 1:
                joint = finite_array(np.sum(ratios, axis=0), (len(MODES),))
            result.append(SignalEvidence(signal_id, tick, _fuse_angles(angles), joint))
        return tuple(result)
