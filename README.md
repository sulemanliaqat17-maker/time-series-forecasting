# Time-Series Forecasting

<img src="assets/banner.svg" alt="Time-Series Forecasting" width="100%">

[![checks](https://github.com/sulemanliaqat17-maker/time-series-forecasting/actions/workflows/checks.yml/badge.svg)](https://github.com/sulemanliaqat17-maker/time-series-forecasting/actions/workflows/checks.yml)

Forecasts the next 12 months with a range around each one, then checks how often that range was right.

The data is 43 years of monthly CO2 measurements from Mauna Loa, Hawaii.

<img src="assets/forecast.png" alt="Measured CO2, the 12-month forecast and its 90% range" width="100%">

**[Try it live](https://sulemanliaqat17-maker-time-series-forecasting-app-h5bpp8.streamlit.app)**. If it is asleep, press the button and give it a minute to wake up.

## Results

Every forecast uses only the past. Models were compared on earlier years, then scored on 48 later forecasts:

| Model | Error when choosing | Error in the final test |
|---|---|---|
| Repeat last year | 1.57 | 1.49 |
| **Last year plus average growth** (chosen) | **0.42** | 0.70 |
| Ridge regression on past changes | 0.45 | 0.49 |
| Holt-Winters | 0.47 | **0.48** |

Errors are average misses in parts per million.

## What I learned

**The best model did not stay the best.** The simple growth model won on the earlier years, so it was the one I had to choose. Later, CO2 began rising faster and the models that adapt did better. I kept the original choice in the table, because picking the winner afterwards would be cheating.

**A range can be wrong without anyone noticing.** The ranges were meant to contain 90% of real values:

| Range | Really contained |
|---|---|
| Calculated once | 71.5% |
| Refreshed as new errors arrive | 87.7% |

I added the refreshed version after seeing the first one fail, so treat 87.7% as promising and not as a final test.

## How it works

| Part | Code |
|---|---|
| Four forecasting models | [`models.py`](forecasting/models.py) |
| Walk-forward testing and conformal ranges | [`backtest.py`](forecasting/backtest.py) |
| The full experiment | [`run.py`](run.py) |

## Run it

```bash
pip install -r requirements.txt
python run.py
streamlit run app.py         # interactive demo
python precompute.py         # only after changing a model: refreshes the demo's saved forecasts
pytest -q
```

---

Built by [Muhammad Suleman](https://github.com/sulemanliaqat17-maker). [See more of my work](https://muhammad-suleman-ai.vercel.app).
