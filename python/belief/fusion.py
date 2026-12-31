"""Baseline decision features without a presumed receiver-to-track assignment."""

import numpy as np


class FeatureFusion:
    def __call__(self, previous, tracks, signals, context):
        def age(last_tick):
            return -1.0 if last_tick is None else (context.tick - last_tick) * context.dt

        values = []
        for track in tracks:
            values.extend(track.mean)
            values.extend(track.covariance.diagonal())
            values.extend((track.existence_prob, age(track.last_update_tick)))
        for signal in signals:
            values.extend(signal.mode_probabilities)
            values.extend((signal.entropy_bits, age(signal.last_mode_tick)))
            if signal.aoa is None:
                values.extend((0., 0., 0., 0., -1.))
            else:
                values.extend(signal.aoa.direction)
                values.extend((signal.aoa.std_rad, age(signal.last_aoa_tick)))
        features = np.asarray(values, dtype=float)
        features.setflags(write=False)
        return features
