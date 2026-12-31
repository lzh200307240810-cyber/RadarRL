"""Constant-velocity prediction and unscented polar observation transform."""

import numpy as np


def positive_definite(matrix):
    symmetric = (matrix + matrix.T) * 0.5
    values, vectors = np.linalg.eigh(symmetric)
    if values[0] >= 1e-12:
        return symmetric
    return (vectors * np.maximum(values, 1e-12)) @ vectors.T


def predict(mean, covariance, seconds, acceleration_psd):
    """Exact linear transition for continuous white acceleration in ENU."""
    t = seconds
    transition = np.eye(6)
    transition[:3, 3:] = np.eye(3) * t
    noise = acceleration_psd * np.kron(
        [[t**3 / 3, t**2 / 2], [t**2 / 2, t]], np.eye(3)
    )
    return transition @ mean, transition @ covariance @ transition.T + noise


def wrap(angle):
    return (angle + np.pi) % (2 * np.pi) - np.pi


def project(mean, covariance, origin, rotation, std, platform_velocity=None):
    """Return the predicted measurement, innovation covariance and Kalman gain."""
    # Scaled UKF with alpha=1, beta=2, kappa=0.
    n = len(mean)
    root = np.linalg.cholesky(n * positive_definite(covariance)).T
    dx = np.vstack((np.zeros(n), root, -root))
    local = (mean[:3] + dx[:, :3] - origin) @ rotation
    x, y, z = local.T
    horizontal = np.hypot(x, y)
    points = np.column_stack((np.hypot(horizontal, z), np.arctan2(y, x),
                              np.arctan2(z, horizontal)))
    if platform_velocity is not None:
        relative = (mean[3:] + dx[:, 3:] - platform_velocity) @ rotation
        rate = np.sum(local * relative, axis=1) / np.maximum(points[:, 0], 1e-12)
        points = np.column_stack((points, rate))
    # Average on the branch nearest the central bearing, including across +/- pi.
    points[:, 1] = points[0, 1] + wrap(points[:, 1] - points[0, 1])
    expected = points[1:].mean(axis=0)
    expected[1] = wrap(expected[1])
    dz = points - expected
    dz[:, 1] = wrap(dz[:, 1])
    weights = np.full(2 * n + 1, 0.5 / n)
    weights[0] = 2.0
    weighted = dz * weights[:, None]
    innovation = positive_definite(dz.T @ weighted + np.diag(np.square(std)))
    cross = dx.T @ weighted
    gain = np.linalg.solve(innovation, cross.T).T
    return expected, innovation, gain


def innovations(measurements, expected, innovation, velocity_period=None):
    residual = measurements - expected
    residual[:, 1] = wrap(residual[:, 1])
    if velocity_period is not None:
        half = velocity_period / 2
        residual[:, 3] = (residual[:, 3] + half) % velocity_period - half
    chol = np.linalg.cholesky(innovation)
    white = np.linalg.solve(chol, residual.T)
    squared = np.sum(white**2, axis=0)
    log_pdf = -0.5 * (squared + len(expected) * np.log(2 * np.pi)) - np.log(chol.diagonal()).sum()
    return residual, squared, log_pdf


def correct(mean, covariance, gain, innovation, residual, weights):
    """Moment-match the missed-detection and single-measurement posteriors."""
    shifts = residual @ gain.T
    shift = weights @ shifts
    spread = shifts.T @ (weights[:, None] * shifts) - np.outer(shift, shift)
    updated = covariance - weights.sum() * gain @ innovation @ gain.T + spread
    return mean + shift, positive_definite(updated)
