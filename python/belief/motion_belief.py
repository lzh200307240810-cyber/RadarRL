"""Geometry-only UKF/JPDA for independent radar frames."""

from perception.belief import UkfJpdaFilter

from .interfaces import MotionBelief


class UkfJpdaMotionEstimator(UkfJpdaFilter):
    def __init__(self, priors, radars, *, acceleration_psd=1.0, gate_squared=16.0):
        super().__init__(priors, radars, acceleration_psd=acceleration_psd, gate_squared=gate_squared)
        if not all(isinstance(t, MotionBelief) for t in self.priors):
            raise ValueError("motion priors must be MotionBelief instances")
        if any(r.iq is not None or r.likelihood is not None for r in radars.values()):
            raise ValueError("motion calibration must contain geometry and detection only")

    def reset(self, dt):
        return self.priors

    def update(self, previous, frames, context):
        return self._filter_interval(previous, frames, context.start_tick, context.tick, context.dt)
