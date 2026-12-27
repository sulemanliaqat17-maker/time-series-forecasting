import json

import pytest

from forecasting.models import MODELS
from precompute import FILE, YEARS, predict

saved = json.loads(FILE.read_text())


def test_every_choice_in_the_demo_is_saved():
    assert set(saved) == {f"{name}/{year}" for name in MODELS for year in YEARS}


@pytest.mark.parametrize("name", MODELS)
def test_saved_forecasts_still_match_the_models(name):
    fresh = predict(name, 1980)
    for key in ("forecast", "width"):
        assert saved[f"{name}/1980"][key] == pytest.approx(fresh[key], abs=0.05)
