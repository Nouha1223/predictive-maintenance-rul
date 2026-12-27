from fastapi.testclient import TestClient
from sklearn.ensemble import RandomForestRegressor

from api.main import app, get_model
from rul.data import add_rul
from rul.features import add_features, feature_columns
from tests.conftest import make_engines


def tiny_model():
    df = add_features(add_rul(make_engines(n_units=4)))
    return RandomForestRegressor(n_estimators=5, random_state=0).fit(df[feature_columns()], df["RUL"])


app.dependency_overrides[get_model] = tiny_model
client = TestClient(app)


def history(n=15):
    e = make_engines(n_units=1, seed=3).head(n).drop(columns="unit")
    return {"readings": e.to_dict("records")}


def test_health():
    assert client.get("/health").json() == {"status": "ok"}


def test_predict_returns_rul_and_alert():
    r = client.post("/predict", json=history())
    assert r.status_code == 200
    body = r.json()
    assert body["rul"] >= 0
    assert body["alert"] in {"green", "orange", "red"}
    assert body["cycles_received"] == 15


def test_missing_sensor_is_rejected():
    payload = history()
    del payload["readings"][0]["s3"]
    assert client.post("/predict", json=payload).status_code == 422


def test_empty_history_is_rejected():
    assert client.post("/predict", json={"readings": []}).status_code == 422
