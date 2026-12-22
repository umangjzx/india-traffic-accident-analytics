"""FastAPI: POST /risk (pre-crash context -> risk estimate), GET /factors (risk-factor table with CIs)."""
from __future__ import annotations

import os

import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from .brief import Briefer
from .data import featurize
from .model import RiskModel
from .official import OfficialDataError, load_snapshot, rates

app = FastAPI(title="Traffic Accident Risk API", version="2.0.0")
MODEL_PATH = os.environ.get("TRAFFIC_MODEL", "traffic_model.joblib")
FACTORS_PATH = os.environ.get("TRAFFIC_FACTORS", "traffic_factors.csv")
briefer = Briefer()
_model: RiskModel | None = None


def get_model() -> RiskModel:
    global _model
    if _model is None:
        try:
            _model = RiskModel.load(MODEL_PATH)
        except (OSError, ValueError) as exc:
            raise HTTPException(503, f"model not available ({type(exc).__name__}); run python -m trafficrisk.train") from exc
    return _model


class Context(BaseModel):
    hour: float | None = Field(default=None, ge=0, le=23)
    Day_of_week: str | None = None
    Age_band_of_driver: str | None = None
    Driving_experience: str | None = None
    Type_of_vehicle: str | None = None
    Light_conditions: str | None = None
    Weather_conditions: str | None = None
    Road_surface_conditions: str | None = None
    Types_of_Junction: str | None = None
    Area_accident_occured: str | None = None
    Number_of_vehicles_involved: int | None = Field(default=None, ge=1, le=20)


@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": _model is not None, "llm": briefer.llm.model if briefer.llm else None}


@app.post("/risk")
def risk(ctx: Context):
    a = get_model().assess(featurize(pd.DataFrame([ctx.model_dump()])))[0]
    return {**a, "brief": briefer.write(a)}


@app.get("/factors")
def factors(significant_only: bool = True, limit: int = 20):
    try:
        t = pd.read_csv(FACTORS_PATH)
    except OSError as exc:
        raise HTTPException(503, "factor table not available; run python -m trafficrisk.train") from exc
    if significant_only:
        t = t[t["significant"]]
    return {"note": "Rates are share of accidents that were serious/fatal. 'significant' = 95% CI excludes the overall rate; with ~87 levels "
                    "tested, a few will be significant by chance.", "rows": t.head(max(1, min(limit, 100))).round(4).to_dict("records")}


@app.get("/official/tamilnadu")
def official_tamilnadu():
    """Official Tamil Nadu and all-India yearly road-accident statistics (MoRTH via data.gov.in), 2021-2024."""
    try:
        snap = load_snapshot()
    except OfficialDataError as exc:
        raise HTTPException(503, f"{exc}; run python -m trafficrisk.official refresh") from exc
    return {"state": snap["state"], "retrieved": snap["retrieved"], "source": snap["source"], "years": rates(snap),
            "note": "Police-recorded state totals, not accident records. Years with no data (2025 onward) are not published yet."}


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("trafficrisk.api:app", host=os.environ.get("HOST", "127.0.0.1"), port=int(os.environ.get("PORT", "8000")))
