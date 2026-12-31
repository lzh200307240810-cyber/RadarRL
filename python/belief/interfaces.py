"""Observation-only contracts. Backends return new state for each decision."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol

import numpy as np

from perception.baseband import MODES
from perception.signals import AoA, SignalEvidence
from perception.validation import probability_rows, validated_motion

if TYPE_CHECKING:
    from sim_engine import ObservationFrame


@dataclass(frozen=True)
class MotionBelief:
    track_id: str
    mean: np.ndarray  # ENU position (m) and velocity (m/s)
    covariance: np.ndarray
    existence_prob: float = 1.0
    last_update_tick: int | None = None  # last scan with coverage, including a miss

    def __post_init__(self):
        mean, cov = validated_motion(self.track_id, self.mean, self.covariance,
                                     self.existence_prob)
        object.__setattr__(self, "mean", mean)
        object.__setattr__(self, "covariance", cov)


@dataclass(frozen=True)
class SignalBelief:
    signal_id: str  # named global hypothesis, independent of the sensing devices
    mode_probabilities: np.ndarray
    last_mode_tick: int | None = None
    aoa: AoA | None = None
    last_aoa_tick: int | None = None

    def __post_init__(self):
        if not self.signal_id or (self.aoa is None) != (self.last_aoa_tick is None):
            raise ValueError("expected a signal ID and a timestamp for each bearing")
        p = probability_rows(self.mode_probabilities, (len(MODES),))
        object.__setattr__(self, "mode_probabilities", p)

    @property
    def last_update_tick(self) -> int | None:
        ticks = (self.last_mode_tick, self.last_aoa_tick)
        return max((t for t in ticks if t is not None), default=None)

    @property
    def signal_probability(self) -> float:
        """Probability of active emission under the noise-only standby model."""
        return float(self.mode_probabilities[1:].sum())

    @property
    def entropy_bits(self) -> float:
        p = self.mode_probabilities
        positive = p[p > 0]
        return float(-positive @ np.log2(positive))


@dataclass(frozen=True)
class StepContext:
    start_tick: int
    tick: int
    dt: float  # seconds per simulation tick
    action: int | None  # None only at reset

    @property
    def delta_t(self) -> float:
        return (self.tick - self.start_tick) * self.dt


@dataclass(frozen=True)
class BeliefState:
    tick: int
    time: float
    episode_id: int | None
    tracks: tuple[MotionBelief, ...]
    signals: tuple[SignalBelief, ...]
    representation: object  # feature vector or model-defined recurrent state


class MotionEstimator(Protocol):
    def reset(self, dt: float) -> tuple[MotionBelief, ...]: ...

    def update(self, previous: tuple[MotionBelief, ...], frames: tuple[ObservationFrame, ...],
               context: StepContext) -> tuple[MotionBelief, ...]: ...


class SignalEstimator(Protocol):
    def reset(self, dt: float, signal_ids: tuple[str, ...]) -> tuple[SignalBelief, ...]: ...

    def update(self, previous: tuple[SignalBelief, ...], evidence: tuple[SignalEvidence, ...],
               context: StepContext) -> tuple[SignalBelief, ...]: ...


class FusionEstimator(Protocol):
    def __call__(self, previous: object | None, tracks: tuple[MotionBelief, ...],
                 signals: tuple[SignalBelief, ...], context: StepContext) -> object: ...
