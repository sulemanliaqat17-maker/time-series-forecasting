import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from forecasting.backtest import conformal_width, walk_forward
from forecasting.models import MODELS
from run import H, series

st.set_page_config(page_title="Time-Series Forecasting", page_icon="📈")
NAMES = {"holt_winters": "Holt-Winters", "ridge_lags": "Ridge regression on past changes",
         "seasonal_drift": "Last year plus average growth", "seasonal_naive": "Repeat last year"}

data = st.cache_data(series)()


@st.cache_data(show_spinner="Testing the model on earlier years...")
def predict(name, origin):
    """Uses only months before `origin`, both for the forecast and for the width of its range."""
    y = data.to_numpy()[:origin]
    errors, _ = walk_forward(y, MODELS[name], len(y) - H - 19 * 3)
    return MODELS[name](y, H), conformal_width(errors)


st.title("Forecast the next 12 months")
st.write("Choose a moment in the past. The model sees only the data before it, then you see what really happened.")
left, right = st.columns(2)
name = left.selectbox("Model", NAMES, format_func=NAMES.get)
year = right.slider("Forecast the year", 1975, 2001, 2001)
origin = data.index.get_loc(pd.Timestamp(year, 1, 1))
forecast, width = predict(name, origin)
real = data.iloc[origin:origin + H]

past = data.iloc[origin - 36:origin + H].rename("value").rename_axis("month").reset_index()
future = pd.DataFrame({"month": real.index, "value": forecast, "low": forecast - width, "high": forecast + width})
y_axis = alt.Y("value:Q", title="CO2 (parts per million)", scale=alt.Scale(zero=False))
tip = [alt.Tooltip("month:T", format="%B %Y"), alt.Tooltip("value:Q", format=".1f", title="CO2")]
st.altair_chart(
    alt.Chart(future).mark_area(opacity=0.25, color="#ee4a8c").encode(x=alt.X("month:T", title=None), y=alt.Y("low:Q", scale=alt.Scale(zero=False)), y2="high:Q")
    + alt.Chart(past).mark_line(color="#a58bff", strokeWidth=2.5).encode(x="month:T", y=y_axis, tooltip=tip)
    + alt.Chart(future).mark_line(color="#ffb270", strokeWidth=2.5, strokeDash=[6, 4]).encode(x="month:T", y=y_axis, tooltip=tip))
st.markdown(":violet[**Purple:** measured]  ·  :orange[**Orange dashes:** forecast]  ·  :red[**Pink band:** 90% range]")

inside = int((np.abs(real.to_numpy() - forecast) <= width).sum())
a, b = st.columns(2)
a.metric("Average miss", f"{np.abs(real.to_numpy() - forecast).mean():.2f} ppm")
b.metric("Months inside the range", f"{inside} of {H}")
st.caption("Monthly CO2 measured at Mauna Loa, Hawaii.")
st.caption("Built by Muhammad Suleman. [Code and results](https://github.com/sulemanliaqat17-maker/time-series-forecasting)")
