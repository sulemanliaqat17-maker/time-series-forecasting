"""Works out every forecast the demo can show, so app.py only has to read them. Run it again after changing a model."""
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd

from forecasting.backtest import conformal_width, walk_forward
from forecasting.models import MODELS
from run import H, series

FILE = Path(__file__).parent / "demo_forecasts.json"
YEARS = range(1975, 2002)


def predict(name, year):
    """Uses only months before `year`, both for the forecast and for the width of its range."""
    data = series()
    y = data.to_numpy()[:data.index.get_loc(pd.Timestamp(year, 1, 1))]
    errors, _ = walk_forward(y, MODELS[name], len(y) - H - 19 * 3)
    return {"forecast": [round(float(v), 4) for v in MODELS[name](y, H)],
            "width": [round(float(v), 4) for v in conformal_width(errors)]}


if __name__ == "__main__":
    jobs = [(name, year) for name in MODELS for year in YEARS]
    with ProcessPoolExecutor(4) as pool:
        results = list(pool.map(predict, *zip(*jobs)))
    FILE.write_text(json.dumps({f"{name}/{year}": r for (name, year), r in zip(jobs, results)}) + "\n")
    print(f"Saved {len(jobs)} forecasts to {FILE.name}")
