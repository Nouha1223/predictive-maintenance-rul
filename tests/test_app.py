"""Runs the Streamlit app with the saved model and the real test engines."""
from pathlib import Path

from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).resolve().parents[1] / "app" / "app.py")


def remaining(app):
    return int(app.metric[1].value)


def test_app_predicts_less_life_as_the_engine_wears():
    app = AppTest.from_file(APP, default_timeout=60).run()
    assert not app.exception
    end_of_history = remaining(app)
    app.sidebar.slider[0].set_value(20).run()
    assert not app.exception
    assert remaining(app) > end_of_history


def test_app_works_with_a_single_cycle():
    app = AppTest.from_file(APP, default_timeout=60).run()
    app.sidebar.slider[0].set_value(1).run()
    assert not app.exception
