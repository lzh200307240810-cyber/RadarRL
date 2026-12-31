"""Synchronous decision intervals over the native simulation clock."""

from collections import Counter
from collections.abc import Mapping, Sequence
from operator import index
from pathlib import Path
from typing import TypedDict

from sim_engine import DeviceSchedule, EventPriority, ModeEvent, ObservationFrame, TruthFrame, World


class Observation(TypedDict):
    tick: int
    time: float
    frames: tuple[ObservationFrame, ...]


def _positive_ticks(value: int) -> int:
    ticks = index(value)
    if not 0 < ticks < 2**63:
        raise ValueError("tick intervals must be positive signed 64-bit integers")
    return ticks


class SimulationEnv:
    """Select a device schedule by index, or use the original 0/1 radar switch."""

    def __init__(
        self,
        scene: str | Path,
        *,
        decision_ticks: int = 50,
        channel_ticks: int = 2,
        sensor_ticks: int = 5,
        max_ticks: int | None = None,
        capture_truth: bool = False,
        action_table: Sequence[DeviceSchedule] | None = None,
    ):
        self._scene = Path(scene)
        self._decision_ticks = _positive_ticks(decision_ticks)
        self._channel_ticks = _positive_ticks(channel_ticks)
        # Keep the M3 keyword for belief callbacks. Each mount owns its scan period.
        self._belief_ticks = _positive_ticks(sensor_ticks)
        self._max_ticks = None if max_ticks is None else _positive_ticks(max_ticks)
        self._capture_truth = capture_truth
        self._actions = None if action_table is None else tuple(action_table)
        if self._actions is not None:
            if not self._actions:
                raise ValueError("action_table cannot be empty")
            if not all(isinstance(item, DeviceSchedule) for item in self._actions):
                raise TypeError("action_table must contain DeviceSchedule entries")
        self._world = None
        self._ready = False

    def reset(self, *, seed: int | None = None):
        if self._world is None:
            self._world = World(self._scene, seed=seed, capture_truth=self._capture_truth)
        else:
            self._world.reset(seed=seed)
        world = self._world
        world.schedule_periodic(self._channel_ticks, "channel", EventPriority.CHANNEL)
        world.schedule_periodic(self._belief_ticks, "belief", EventPriority.BELIEF)
        world.schedule_periodic(self._decision_ticks, "decision", EventPriority.DECISION)
        self._ready = True
        obs: Observation = {"tick": 0, "time": 0.0, "frames": ()}
        return obs, {"seed": world.seed, "dt": world.dt}

    def step(self, action: int, *,
             beams: Mapping[tuple[int, int], tuple[float, float]] | None = None):
        """Optionally steer selected panels in local (azimuth, elevation) radians for this step."""
        if not self._ready or self._world is None:
            raise RuntimeError("call reset() before stepping a new episode")
        action = index(action)
        world = self._world
        ticks = self._decision_ticks
        if self._max_ticks is not None:
            ticks = min(ticks, self._max_ticks - world.tick)
        commands = {} if beams is None else dict(beams)
        if self._actions is None:
            if action not in (0, 1):
                raise ValueError("expected action 0 (idle) or 1 (request sampling)")
            info = world.advance(ticks, sample_sensors=bool(action), beams=commands)
        else:
            if not 0 <= action < len(self._actions):
                raise ValueError("action outside the configured device table")
            info = world.advance(ticks, schedule=self._actions[action], beams=commands)
        truncated = self._max_ticks is not None and info["tick"] >= self._max_ticks
        self._ready = not truncated
        obs: Observation = {
            "tick": info["tick"],
            "time": info["time"],
            "frames": info["observations"],
        }
        details = {**info, "action": action}
        if commands:
            details["beams"] = commands
        if self._actions is not None:
            details["schedule"] = self._actions[action]
            # One sampled scan counts once even when it returns no detections.
            details["sample_counts"] = {
                "radars": Counter((f.platform_id, f.sensor_id)
                                  for f in obs["frames"] if f.sampled),
                "receivers": Counter((f.platform_id, f.receiver_id)
                                     for f in info["receiver_frames"]),
            }
        return obs, 0.0, False, truncated, details

    def snapshot(self):
        """Return a separate truth snapshot for evaluation."""
        if self._world is None:
            raise RuntimeError("call reset() before requesting a snapshot")
        return self._world.snapshot()

    def truth_frames(self) -> tuple[TruthFrame, ...]:
        """Evaluation only. Read the latest interval's labels before stepping again."""
        if self._world is None:
            raise RuntimeError("call reset() before requesting truth frames")
        return self._world.truth_frames()

    def mode_changes(self) -> tuple[ModeEvent, ...]:
        """Evaluation only. Include tick zero in the first nonempty interval."""
        if self._world is None:
            raise RuntimeError("call reset() before requesting mode changes")
        return self._world.mode_changes()

    def close(self):
        if self._world is not None:
            self._world.finish_recording()
            self._world = None
        self._ready = False
