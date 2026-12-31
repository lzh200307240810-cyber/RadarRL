"""Exact one-to-one joint association for small gated track groups."""

import numpy as np


def marginals(log_odds):
    """Rows are tracks. Column zero of the result is the unmatched probability.

    Each input edge is a log likelihood ratio against the baseline of an
    unmatched track and a clutter return. A gated-out edge is minus infinity.
    """
    n, m = log_odds.shape
    result = np.zeros((n, m + 1))
    result[:, 0] = 1.0
    if not m:
        return result
    if n == 1:
        # With one track, missed detection and all hits are mutually exclusive.
        result[0, 0] = 0.0
        result[0, 1:] = log_odds[0]
        result -= result.max()
        np.exp(result, out=result)
        return result / result.sum()
    tracks = np.flatnonzero(np.isfinite(log_odds).any(axis=1))
    returns = np.flatnonzero(np.isfinite(log_odds).any(axis=0))
    if not len(tracks):
        return result
    # Each bit records whether a given track has already claimed a return.
    states = 1 << len(tracks)
    if states * (len(returns) + 1) > 2**21:
        raise ValueError("JPDA table exceeds the small-group limit; reduce the gated group")
    masks = np.arange(states)
    edges = []
    for i, track in enumerate(tracks):
        bit = 1 << i
        free = masks[(masks & bit) == 0]
        edges.append((track, free, free | bit))

    forward = np.full((len(returns) + 1, states), -np.inf)
    forward[0, 0] = 0.0
    for j, measurement in enumerate(returns):
        current = forward[j]
        following = forward[j + 1]
        following[:] = current  # This return is clutter.
        for track, free, used in edges:
            weight = log_odds[track, measurement]
            following[used] = np.logaddexp(following[used], current[free] + weight)

    log_total = np.logaddexp.reduce(forward[-1])
    for track, free, _ in edges:
        result[track, 0] = np.exp(np.logaddexp.reduce(forward[-1, free]) - log_total)
    backward = np.zeros(states)
    for j in reversed(range(len(returns))):
        measurement = returns[j]
        previous = backward.copy()
        for track, free, used in edges:
            terms = log_odds[track, measurement] + backward[used]
            previous[free] = np.logaddexp(previous[free], terms)
            mass = np.logaddexp.reduce(forward[j, free] + terms)
            result[track, measurement + 1] = np.exp(mass - log_total)
        backward = previous
    return result / result.sum(axis=1, keepdims=True)
