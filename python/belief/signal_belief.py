"""Global signal posteriors from associated evidence and a per-tick Markov prior."""

import numpy as np

from perception import baseband
from perception.validation import probability_rows

from .interfaces import SignalBelief


class BayesianSignalEstimator:
    def __init__(self, *, transition=None):
        n = len(baseband.MODES)
        if transition is None:
            transition = baseband.mode_transition()
        self.transition = probability_rows(transition, (n, n))

    def reset(self, dt, signal_ids):
        n = len(baseband.MODES)
        uniform = np.full(n, 1 / n)
        return tuple(SignalBelief(name, uniform) for name in signal_ids)

    def update(self, previous, evidence, context):
        # Many regions share deadlines. Reuse each transition power for this interval only.
        powers = {1: self.transition}

        def predict(probabilities, ticks):
            if not ticks:
                return probabilities
            if ticks not in powers:
                powers[ticks] = np.linalg.matrix_power(self.transition, ticks)
            p = probabilities @ powers[ticks]
            return p / p.sum()

        by_signal = {s.signal_id: [] for s in previous}
        for item in evidence:
            by_signal[item.signal_id].append(item)

        updated = []
        for signal in previous:
            tick = context.start_tick
            last_mode = signal.last_mode_tick
            aoa, last_aoa = signal.aoa, signal.last_aoa_tick
            p = signal.mode_probabilities
            for item in by_signal[signal.signal_id]:
                if item.aoa is not None:
                    # Keep the latest simultaneous estimate, without a static-source assumption.
                    aoa, last_aoa = item.aoa, item.tick
                if item.log_ratios is not None:
                    p = predict(p, item.tick - tick)
                    with np.errstate(divide="ignore"):
                        p = baseband.probabilities(np.log(p) + item.log_ratios)
                    tick = last_mode = item.tick
            p = predict(p, context.tick - tick)
            updated.append(SignalBelief(signal.signal_id, p, last_mode, aoa, last_aoa))
        return tuple(updated)
