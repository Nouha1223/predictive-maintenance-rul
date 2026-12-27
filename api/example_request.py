"""Send the history of test engine 1 to the running API.  Run: python api/example_request.py"""
import httpx

from rul.config import DATA_DIR
from rul.data import load_cmapss

df = load_cmapss(DATA_DIR / "test_FD001.txt")
engine = df[df["unit"] == 1].drop(columns="unit")
r = httpx.post("http://127.0.0.1:8000/predict", json={"readings": engine.to_dict("records")})
print(r.status_code, r.json())
