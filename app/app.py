"""Streamlit app: replay the life of an engine and follow its predicted remaining life.
Run from the project root:   streamlit run app/app.py
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))   # works without "pip install -e ." (Streamlit Cloud)
from rul.config import ALERT_ORANGE, ALERT_RED, DATA_DIR  # noqa: E402
from rul.data import load_cmapss  # noqa: E402
from rul.features import add_features, feature_columns, sensor_columns  # noqa: E402
from rul.predict import alert_level, load_model, predict_rul  # noqa: E402

st.set_page_config(page_title="Engine health monitor", page_icon="🛠️", layout="wide")
st.title("Engine health monitor")
st.caption("Predicts how many cycles an aircraft engine can still run, from its sensor history "
           "(simulated engines, NASA C-MAPSS). Use the slider to replay an engine's life.")

model = st.cache_resource(load_model)()
engines = st.cache_data(load_cmapss)(DATA_DIR / "test_FD001.txt")

units = sorted(engines["unit"].unique())
unit = st.sidebar.selectbox("Engine", units, index=units.index(81))
full = engines[engines["unit"] == unit]
max_c = int(full["cycle"].max())
upto = st.sidebar.slider("Replay history up to cycle", 1, max_c, max_c)
history = full[full["cycle"] <= upto]

rul = predict_rul(model, history)
label = {"red": "🔴 Maintenance needed now", "orange": "🟠 Plan maintenance soon",
         "green": "🟢 Healthy"}[alert_level(rul)]

c1, c2, c3 = st.columns(3)
c1.metric("Cycles recorded", upto)
c2.metric("Predicted remaining cycles", f"{rul:.0f}")
c3.markdown(f"### {label}")
st.caption(f"Red below {ALERT_RED} cycles, orange below {ALERT_ORANGE}. "
           "The model is trained with a maximum of 125 cycles: a value close to 125 means \"no visible wear\".")

past = model.predict(add_features(history)[feature_columns()]).clip(min=0)
fig, ax = plt.subplots(figsize=(11, 3.2))
ax.axhspan(0, ALERT_RED, color="#dc3c3d", alpha=0.12, lw=0)
ax.axhspan(ALERT_RED, ALERT_ORANGE, color="#fbb315", alpha=0.12, lw=0)
ax.plot(history["cycle"], past, color="#257de0", lw=2)
ax.plot(history["cycle"].iloc[-1], past[-1], "o", color="#257de0", ms=8)
ax.set(title=f"Engine {unit}: predicted remaining life over time", xlabel="Cycle",
       ylabel="Remaining cycles", ylim=(0, 135), xlim=(0, max_c + 2))
ax.spines[["top", "right"]].set_visible(False)
st.pyplot(fig)
plt.close(fig)

sensors = st.multiselect("Sensors to display", sensor_columns(), default=["s4", "s7", "s11", "s15"], max_selections=4)
if sensors:
    fig, axes = plt.subplots(1, len(sensors), figsize=(11, 2.6), squeeze=False)
    for ax, s in zip(axes.flat, sensors):
        ax.plot(history["cycle"], history[s], color="#c2c2c2", lw=1)
        ax.plot(history["cycle"], history[s].rolling(10, min_periods=1).mean(), color="#257de0", lw=2)
        ax.set(title=s, xlabel="Cycle")
        ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)
    st.caption("Grey: raw values. Blue: mean of the last 10 cycles.")
