"""Shared array and frame checks for observation-only estimators."""

from math import isclose
from operator import index

import numpy as np


def finite_array(value, shape):
    result = np.array(value, dtype=float, copy=True)
    if result.shape != shape or not np.isfinite(result).all():
        raise ValueError(f"expected finite array with shape {shape}")
    result.setflags(write=False)
    return result


def probability_rows(value, shape):
    result = finite_array(value, shape)
    if (result < 0).any() or np.any(np.abs(result.sum(axis=-1) - 1) > 1e-9):
        raise ValueError("each probability row must be nonnegative and sum to one")
    return result


def validated_motion(track_id, mean, covariance, existence_prob):
    """Copy and validate the common kinematics of joint and motion-only tracks."""
    if not track_id or not 0 <= existence_prob <= 1:
        raise ValueError("expected a track ID and existence probability in [0, 1]")
    cov = finite_array(covariance, (6, 6))
    if not np.allclose(cov, cov.T) or np.linalg.eigvalsh(cov)[0] < -1e-9:
        raise ValueError("covariance must be symmetric positive semidefinite")
    return finite_array(mean, (6,)), cov


def validate_frames(frames, device_field, start, end, dt, episode):
    """Check a single ordered device stream in (start, end] and infer its episode."""
    tick = start
    seen = set()
    for frame in frames:
        frame_tick = index(frame.tick)
        key = (frame_tick, frame.platform_id, getattr(frame, device_field))
        if (frame_tick <= start or not tick <= frame_tick <= end or key in seen
                or not isclose(frame.time, frame_tick * dt, rel_tol=1e-12)):
            raise ValueError("duplicate, out-of-order or mistimed frame")
        if episode is not None and frame.episode_id != episode:
            raise ValueError("reset the estimator for a new episode")
        seen.add(key)
        tick, episode = frame_tick, frame.episode_id
    return episode
