"""One radar aperture and eight individually scheduled azimuth sectors."""

from pathlib import Path

import numpy as np

from belief import BayesianSignalEstimator, BeliefManager, MotionBelief, UkfJpdaMotionEstimator
from perception.baseband import IqLikelihood
from perception.belief import RadarCalibration
from perception.sectors import SectorPerception
from sim_engine import DeviceSchedule


SCENE = Path(__file__).resolve().parents[2] / "scenes" / "array_station.json"
RADAR = (1, 1)
SECTORS = tuple((1, i) for i in range(1, 9))
DEVICE_ACTIONS = (
    DeviceSchedule(),
    DeviceSchedule(radars=[RADAR]),
    DeviceSchedule(receivers=SECTORS),
    DeviceSchedule(radars=[RADAR], receivers=SECTORS),
    *(DeviceSchedule(receivers=[key]) for key in SECTORS),
    *(DeviceSchedule(receivers=[key, SECTORS[(i + 1) % len(SECTORS)]])
      for i, key in enumerate(SECTORS)),
)


def make_belief_manager():
    prior = MotionBelief("A", np.array([102, 23, 4, 3, 2, 0]),
                         np.diag([25, 25, 25, 9, 9, 9]), .98)
    # Scenario calibration in m, radians and m/s. No target state enters perception.
    radar = RadarCalibration((.2, .012, .012), .98, .01, 340, radial_velocity_std_mps=.1)
    motion = UkfJpdaMotionEstimator([prior], {RADAR: radar})
    rx = IqLikelihood(signal_power=1e-6, noise_power=1e-8)
    sectors = SectorPerception("band-7", 7, {key: rx for key in SECTORS})
    return BeliefManager(motion, BayesianSignalEstimator(), perception=sectors)
