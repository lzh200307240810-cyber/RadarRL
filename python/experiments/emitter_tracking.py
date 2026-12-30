"""Shared scenario selection, receiver calibration and priors for the tracking experiment."""

from pathlib import Path

import numpy as np

from perception.baseband import IqLikelihood, MODES
from perception.belief import RadarCalibration, TargetBelief, UkfJpdaEstimator


SCENE = Path(__file__).resolve().parents[2] / "scenes" / "emitter_iq.json"
CATEGORICAL_SCENE = SCENE.with_name("emitter_tracking.json")
ACTIONS = (1, 1, 0, 1, 1, 1, 1, 1, 1, 1)


def make_estimator(*, categorical=False):
    # External coarse priors and receiver calibration, independent of simulation truth.
    covariance = np.diag([25, 25, 25, 16, 16, 16])
    n = len(MODES)
    uniform = np.full(n, 1 / n)
    priors = [
        TargetBelief("A", [97, 3, 1, 8, 0, 0], covariance, uniform, 0.98),
        TargetBelief("B", [2, 196, 305, 0, 8, 0], covariance, uniform, 0.98),
    ]
    receiver = RadarCalibration(
        std=(2.0, 0.01, 0.005), detection_probability=0.8,
        false_alarms_per_scan=1.5, false_alarm_max_range_m=800,
        iq=None if categorical else IqLikelihood(),
        no_signal_class=0 if categorical else None,
        likelihood=[
            # None    VS   RWS   TWS   STT
            [1.00, 0.00, 0.00, 0.00, 0.00],
            [0.10, 0.74, 0.10, 0.04, 0.02],
            [0.10, 0.07, 0.55, 0.25, 0.03],
            [0.10, 0.03, 0.25, 0.55, 0.07],
            [0.10, 0.01, 0.02, 0.07, 0.80],
        ] if categorical else None,
    )
    transition = np.full((n, n), 0.002 / (n - 1))
    np.fill_diagonal(transition, 0.998)
    return UkfJpdaEstimator(
        priors, {(1, 1): receiver}, mode_names=MODES, transition=transition,
    )
