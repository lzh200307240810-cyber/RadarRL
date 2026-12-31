"""Coordinate two observation streams at simulation decision boundaries."""

from heapq import merge
from math import isclose, isfinite
from operator import index

from perception.signals import SignalPerception
from perception.validation import validate_frames

from .fusion import FeatureFusion
from .interfaces import (
    BeliefState, FusionEstimator, MotionEstimator, SignalEstimator, StepContext,
)


class BeliefManager:
    def __init__(self, motion: MotionEstimator, signal: SignalEstimator,
                 fusion: FusionEstimator | None = None, *, perception: SignalPerception):
        self.motion = motion
        self.signal = signal
        self.perception = perception
        self.fusion = FeatureFusion() if fusion is None else fusion
        self._state: BeliefState | None = None

    def reset(self, dt: float) -> BeliefState:
        if not isfinite(dt) or dt <= 0:
            raise ValueError("dt must be positive and finite")
        tracks = self.motion.reset(dt)
        signals = self.signal.reset(dt, self.perception.signal_ids)
        representation = self.fusion(None, tracks, signals, StepContext(0, 0, dt, None))
        self._dt = dt
        self._state = BeliefState(0, 0.0, None, tracks, signals, representation)
        return self._state

    def get_belief(self) -> BeliefState:
        if self._state is None:
            raise RuntimeError("reset the belief manager before the first decision")
        return self._state

    def update(self, obs, action: int, *, receiver_frames=(), signal_observations=(),
               episode_id=None) -> BeliefState:
        """Accept raw I/Q or calibrated observations, once per device and tick."""
        previous = self.get_belief()
        start, end = previous.tick, index(obs["tick"])
        if end <= start or not isclose(obs["time"], end * self._dt, rel_tol=1e-12):
            raise ValueError("decision time must advance on the configured clock")
        if episode_id is None:
            episode_id = previous.episode_id
        elif previous.episode_id is not None and episode_id != previous.episode_id:
            raise ValueError("reset the belief manager for a new episode")
        radar_frames = tuple(obs["frames"])
        episode_id = validate_frames(radar_frames, "sensor_id", start, end, self._dt, episode_id)
        calibrated = map(self.perception.observe, receiver_frames)
        measurements = tuple(merge(calibrated, signal_observations, key=lambda item: item.tick))
        episode_id = validate_frames(measurements, "receiver_id", start, end,
                                     self._dt, episode_id)
        evidence = self.perception.fuse(measurements)

        context = StepContext(start, end, self._dt, index(action))
        tracks = self.motion.update(previous.tracks, radar_frames, context)
        signals = self.signal.update(previous.signals, evidence, context)
        representation = self.fusion(previous.representation, tracks, signals, context)
        self._state = BeliefState(end, obs["time"], episode_id, tracks, signals,
                                  representation)
        return self._state
