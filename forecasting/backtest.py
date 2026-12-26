"""Walk-forward testing: always train on the past and score on the months that follow."""
import numpy as np


def walk_forward(y, model, start, h=12, step=3):
    """Returns errors with shape (forecasts, h) and the origin of each forecast."""
    origins = list(range(start, len(y) - h + 1, step))
    errors = np.array([y[t:t + h] - model(y[:t], h) for t in origins])
    return errors, origins


def scale(y, season=12):
    """Average error of repeating last year inside the training data, used for MASE."""
    return np.mean(np.abs(y[season:] - y[:-season]))


def rolling_coverage(errors, origins, h, level=0.9, memory=20):
    """Coverage when the range is refreshed before each forecast, using only errors already observed."""
    inside = []
    for i, origin in enumerate(origins):
        known = [j for j in range(i) if origins[j] + h <= origin][-memory:]
        if len(known) == memory:
            inside.append((origin, np.abs(errors[i]) <= conformal_width(errors[known], level)))
    return inside


def conformal_width(errors, level=0.9):
    """Per-step half-width that covered `level` of past absolute errors, with the finite-sample correction."""
    n = len(errors)
    rank = min(n, int(np.ceil((n + 1) * level)))
    return np.sort(np.abs(errors), axis=0)[rank - 1]
