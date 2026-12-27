"""REST API serving the RUL model.

Local run:  uvicorn api.main:app --reload     then open http://127.0.0.1:8000/docs
"""
from functools import lru_cache

import pandas as pd
from fastapi import Depends, FastAPI
from pydantic import BaseModel, Field

from rul.predict import alert_level, load_model, predict_rul

app = FastAPI(title="Engine RUL API", version="0.1.0",
              description="Predicts the Remaining Useful Life of a turbofan engine from its sensor history.")


class Reading(BaseModel):
    """Sensor values of one engine at one cycle (same columns as the C-MAPSS files)."""
    cycle: int = Field(ge=1)
    setting_1: float
    setting_2: float
    setting_3: float
    s1: float
    s2: float
    s3: float
    s4: float
    s5: float
    s6: float
    s7: float
    s8: float
    s9: float
    s10: float
    s11: float
    s12: float
    s13: float
    s14: float
    s15: float
    s16: float
    s17: float
    s18: float
    s19: float
    s20: float
    s21: float


class EngineHistory(BaseModel):
    readings: list[Reading] = Field(min_length=1, description="One item per cycle, oldest first")


class Prediction(BaseModel):
    rul: float = Field(description="Predicted remaining cycles before failure")
    alert: str = Field(description="green / orange / red")
    cycles_received: int


@lru_cache
def get_model():
    return load_model()


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict", response_model=Prediction)
def predict(history: EngineHistory, model=Depends(get_model)):
    df = pd.DataFrame([r.model_dump() for r in history.readings])
    rul = predict_rul(model, df)
    return Prediction(rul=round(rul, 1), alert=alert_level(rul), cycles_received=len(df))
