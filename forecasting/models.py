"""Four ways to forecast a monthly series. Each takes the past and returns the next `h` months."""
import warnings

import numpy as np
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from statsmodels.tsa.holtwinters import ExponentialSmoothing

SEASON = 12


def seasonal_naive(y, h):
    """Repeat last year."""
    return np.resize(y[-SEASON:], h)


def seasonal_drift(y, h):
    """Repeat last year, plus the average yearly change over the last five years."""
    growth = np.mean(y[-SEASON:] - y[-6 * SEASON:-5 * SEASON]) / 5
    return np.array([y[-SEASON + i % SEASON] + growth * (i // SEASON + 1) for i in range(h)])


def holt_winters(y, h):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fit = ExponentialSmoothing(y, trend="add", seasonal="add", seasonal_periods=SEASON,
                                   initialization_method="estimated").fit()
    return np.asarray(fit.forecast(h))


LAGS = [1, 2, 3, 6, 12]


def ridge_lags(y, h):
    """Learns the month-to-month change relative to the same month last year, one direct model per step."""
    change = y[SEASON:] - y[:-SEASON]
    start = max(LAGS)
    rows = np.array([[change[t - lag] for lag in LAGS] for t in range(start, len(change) + 1)])
    out = []
    for step in range(1, h + 1):
        target = change[start + step - 1:]
        model = make_pipeline(StandardScaler(), Ridge(alpha=10.0)).fit(rows[:len(target)], target)
        base = y[-SEASON + (step - 1) % SEASON]
        out.append(base + model.predict(rows[-1:])[0])
    return np.array(out)


MODELS = {"seasonal_naive": seasonal_naive, "seasonal_drift": seasonal_drift,
          "holt_winters": holt_winters, "ridge_lags": ridge_lags}
