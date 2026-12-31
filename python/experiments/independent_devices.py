"""External priors and instrument calibration for the independent-device demo."""

from pathlib import Path

import numpy as np

from belief import BayesianSignalEstimator, BeliefManager, MotionBelief, UkfJpdaMotionEstimator
from perception.baseband import IqLikelihood
from perception.belief import RadarCalibration
from perception.signals import SignalPerception, SignalRegion
from sim_engine import DeviceSchedule


SCENE = Path(__file__).resolve().parents[2] / "scenes" / "independent_devices.json"

# Action numbers belong to this experiment, not the engine.
RADAR = (1, 1)
RX1, RX2 = (1, 1), (1, 2)
DEVICE_ACTIONS = (
    DeviceSchedule(),
    DeviceSchedule(radars=[RADAR]),
    DeviceSchedule(receivers=[RX1]),
    DeviceSchedule(receivers=[RX2]),
    DeviceSchedule(receivers=[RX1, RX2]),
    DeviceSchedule(radars=[RADAR], receivers=[RX1]),
    DeviceSchedule(radars=[RADAR], receivers=[RX2]),
    DeviceSchedule(radars=[RADAR], receivers=[RX1, RX2]),
)


def make_belief_manager(*, fusion=None, perception=None):
    prior = MotionBelief("A", np.array([97, 3, 1, 8, 0, 0]),
                         np.diag([25, 25, 25, 16, 16, 16]), 0.98)
    radar = RadarCalibration(std=(0, 0, 0), detection_probability=1.0,
                             false_alarms_per_scan=0, false_alarm_max_range_m=1000)
    motion = UkfJpdaMotionEstimator([prior], {(1, 1): radar})
    if perception is None:
        # This scene supplies two tuned bands with no measured bearings.
        regions = [SignalRegion("band-7", 7), SignalRegion("band-8", 8)]
        perception = SignalPerception(regions, {
            RX1: IqLikelihood(signal_power=1e-6, noise_power=1e-6),
            RX2: IqLikelihood(signal_power=0.5, noise_power=0.1),
        })
    return BeliefManager(motion, BayesianSignalEstimator(), fusion, perception=perception)
