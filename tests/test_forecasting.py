import numpy as np
import pytest

from forecasting.backtest import conformal_width, walk_forward
from forecasting.models import MODELS

T = np.arange(240)
SERIES = 300 + 0.1 * T + 3 * np.sin(2 * np.pi * T / 12)


@pytest.mark.parametrize("name", MODELS)
def test_shape_and_sanity(name):
    out = MODELS[name](SERIES, 12)
    assert out.shape == (12,) and np.isfinite(out).all()
    assert abs(out.mean() - SERIES[-12:].mean()) < 5


@pytest.mark.parametrize("name", ["seasonal_drift", "holt_winters", "ridge_lags"])
def test_trend_and_season_are_learned(name):
    assert np.abs(SERIES[228:] - MODELS[name](SERIES[:228], 12)).mean() < 0.3


def test_models_never_see_the_future():
    seen = []
    walk_forward(SERIES, lambda past, h: seen.append(len(past)) or np.zeros(h), 200, 12, 5)
    assert seen == list(range(200, 229, 5))


def test_conformal_width_covers_new_errors():
    rng = np.random.default_rng(0)
    width = conformal_width(rng.normal(size=(500, 12)))
    assert 0.87 < (np.abs(rng.normal(size=(2000, 12))) <= width).mean() < 0.93
