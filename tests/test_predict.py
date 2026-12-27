from sklearn.dummy import DummyRegressor

from rul.data import add_rul
from rul.features import add_features, feature_columns
from rul.predict import predict_rul
from tests.conftest import make_engines


def test_prediction_is_never_negative():
    df = add_features(add_rul(make_engines()))
    model = DummyRegressor(constant=-50, strategy="constant").fit(df[feature_columns()], df["RUL"])
    assert predict_rul(model, make_engines(n_units=1).drop(columns="unit")) == 0


def test_history_order_does_not_matter():
    """The API must give the same answer if the readings arrive shuffled."""
    df = add_features(add_rul(make_engines()))
    from sklearn.linear_model import LinearRegression
    model = LinearRegression().fit(df[feature_columns()], df["RUL"])
    h = make_engines(n_units=1).drop(columns="unit")
    assert abs(predict_rul(model, h) - predict_rul(model, h.sample(frac=1, random_state=0))) < 1e-6
