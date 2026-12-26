import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from statsmodels.datasets import co2

from forecasting.backtest import conformal_width, rolling_coverage, scale, walk_forward
from forecasting.models import MODELS

H = 12


def series():
    """Monthly average CO2 at Mauna Loa. Gaps are filled only from earlier values, never later ones."""
    monthly = co2.load_pandas().data["co2"].resample("MS").mean()
    return monthly.ffill().loc["1959":]


def main():
    s = series()
    y = s.to_numpy()
    tune, test = int(len(y) * 0.45), int(len(y) * 0.70)
    unit, table, errors = scale(y[:tune]), {}, {}
    for name, model in MODELS.items():
        early, _ = walk_forward(y[:test], model, tune)
        late, origins = walk_forward(y, model, test)
        errors[name] = (early, late)
        table[name] = {"selection_mae": np.abs(early).mean(), "test_mae": np.abs(late).mean(),
                       "test_mase": np.abs(late).mean() / unit}
    best = min(table, key=lambda n: table[n]["selection_mae"])  # chosen before looking at the test period
    width = conformal_width(errors[best][0])
    coverage = float((np.abs(errors[best][1]) <= width).mean())
    # Growth keeps speeding up, so old errors go stale. Refresh the range as new errors arrive.
    every, places = walk_forward(y, MODELS[best], tune)
    recent = [ok for origin, ok in rolling_coverage(every, places, H) if origin >= test]
    result = {"months": len(y), "test_forecasts": len(origins), "horizon": H, "chosen": best,
              "models": {n: {k: round(float(v), 3) for k, v in r.items()} for n, r in table.items()},
              "interval_target": 0.9, "coverage_fixed_range": round(coverage, 3),
              "coverage_refreshed_range": round(float(np.mean(recent)), 3), "refreshed_forecasts": len(recent)}
    print(json.dumps(result, indent=2))
    Path("results.json").write_text(json.dumps(result, indent=2) + "\n")

    t = len(y) - H
    forecast = MODELS[best](y[:t], H)
    width = conformal_width(np.array([e for e, o in zip(every, places) if o + H <= t][-20:]))
    fig, ax = plt.subplots(figsize=(10, 4.2), facecolor="white")
    ax.plot(s.index[t - 48:], y[t - 48:], color="#3b3b4f", lw=2, label="Measured")
    ax.plot(s.index[t:], forecast, color="#5b3fd6", lw=2, label="Forecast")
    ax.fill_between(s.index[t:], forecast - width, forecast + width, color="#5b3fd6", alpha=0.18, lw=0, label="90% range")
    ax.set_ylabel("CO2 (parts per million)")
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color="#e8e8ee")
    ax.legend(frameon=False, loc="upper left")
    fig.tight_layout()
    Path("assets").mkdir(exist_ok=True)
    fig.savefig("assets/forecast.png", dpi=150)


if __name__ == "__main__":
    main()
