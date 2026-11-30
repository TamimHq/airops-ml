"""AirOps ML — REST API.

    uvicorn api.main:app --reload            # local
    docker run -p 8000:8000 airops-ml        # container
Docs at http://localhost:8000/docs
"""
from __future__ import annotations

import datetime as dt
import os
import re
import sys
from contextlib import asynccontextmanager
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
# Lets `uvicorn api.main:app` work even if the package wasn't pip-installed.
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from fastapi import FastAPI, HTTPException, Query  # noqa: E402
from fastapi.responses import RedirectResponse  # noqa: E402
from pydantic import BaseModel, ConfigDict, Field, field_validator  # noqa: E402

from airops import __version__
from airops.delay import DelayPredictor
from airops.demand import DemandForecaster

# Resolve relative to the repo, not the current directory, so the API finds
# the models whichever folder you start it from.
MODEL_DIR = Path(os.getenv("MODEL_DIR", ROOT / "models"))
state: dict = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    for name, cls, sub in [("delay", DelayPredictor, "delay"),
                           ("demand", DemandForecaster, "demand")]:
        try:
            state[name] = cls(MODEL_DIR / sub)
        except Exception as e:  # keep the API up even if one model is missing
            state[name] = None
            print(f"[warn] {name} model not loaded from {MODEL_DIR / sub}: {e}")
    yield
    state.clear()


app = FastAPI(
    title="AirOps ML",
    version=__version__,
    description="Flight disruption-risk scoring and passenger demand forecasting.",
    lifespan=lifespan,
)

HHMM = re.compile(r"^([01]\d|2[0-3]):?([0-5]\d)$")


class Flight(BaseModel):
    # Pre-fills a valid request in Swagger's "Try it out".
    model_config = ConfigDict(json_schema_extra={"examples": [{
        "date": "2015-12-23", "airline": "AA", "origin": "ORD", "dest": "LGA",
        "sched_dep": "18:30", "sched_arr": "21:45",
        "scheduled_time": 135, "distance": 733,
    }]})

    date: dt.date = Field(examples=["2015-12-23"])
    airline: str = Field(examples=["AA"], description="IATA airline code")
    origin: str = Field(examples=["ORD"], description="IATA airport code")
    dest: str = Field(examples=["LGA"])
    sched_dep: str = Field(examples=["17:45"], description="local time HH:MM")
    sched_arr: str = Field(examples=["21:05"], description="local time HH:MM")
    scheduled_time: float = Field(gt=0, examples=[140], description="block minutes")
    distance: float = Field(gt=0, examples=[733], description="miles")
    tail_number: str | None = None
    # optional schedule context; filled from historical medians if omitted
    origin_hour_deps: int | None = Field(None, ge=0)
    dest_hour_arrs: int | None = Field(None, ge=0)
    origin_day_deps: int | None = Field(None, ge=0)
    leg_of_day: int | None = Field(None, ge=1)
    tail_legs_today: int | None = Field(None, ge=1)
    turnaround_min: float | None = Field(None, ge=0)

    @field_validator("airline", "origin", "dest")
    @classmethod
    def upper(cls, v: str) -> str:
        return v.strip().upper()

    @field_validator("sched_dep", "sched_arr")
    @classmethod
    def hhmm(cls, v: str) -> str:
        m = HHMM.match(v.strip())
        if not m:
            raise ValueError("time must be HH:MM (00:00–23:59)")
        return f"{m.group(1)}{m.group(2)}"

    def record(self) -> dict:
        d = self.model_dump()
        d["sched_dep"] = int(d["sched_dep"])
        d["sched_arr"] = int(d["sched_arr"])
        return d


class Driver(BaseModel):
    feature: str
    value: float | int | str | None
    effect: str
    shap: float


class DelayPrediction(BaseModel):
    disruption_probability: float
    risk_band: str
    flagged: bool
    network_base_rate: float
    top_drivers: list[Driver]


def _need(name: str):
    m = state.get(name)
    if m is None:
        raise HTTPException(503, f"{name} model not loaded — train it first (see README)")
    return m


@app.get("/", include_in_schema=False)
def root():
    return RedirectResponse("/docs")


@app.get("/health")
def health():
    return {"status": "ok", "version": __version__,
            "models": {k: v is not None for k, v in state.items()}}


@app.post("/predict/delay", response_model=DelayPrediction)
def predict_delay(flight: Flight):
    """Probability that a flight is cancelled, diverted or arrives 15+ min late,
    with the top factors driving the score."""
    return _need("delay").predict([flight.record()])[0]


@app.post("/predict/delay/batch", response_model=list[DelayPrediction])
def predict_delay_batch(flights: list[Flight]):
    if not 1 <= len(flights) <= 5000:
        raise HTTPException(422, "send between 1 and 5000 flights")
    return _need("delay").predict([f.record() for f in flights])


@app.get("/forecast/segments")
def segments():
    m = _need("demand")
    return {"segments": m.segments(), "best_model": m.meta["best_model"],
            "last_actual": m.meta["last_actual"]}


@app.get("/forecast/demand")
def forecast_demand(segment: str = Query(..., examples=["Asia"]),
                    horizon: int = Query(12, ge=1, le=12),
                    model: str | None = Query(None, description="default: best backtested")):
    m = _need("demand")
    if segment not in m.segments():
        raise HTTPException(404, f"unknown segment; choose from {m.segments()}")
    if model and model not in m.meta["backtest"]:
        raise HTTPException(404, f"unknown model; choose from {list(m.meta['backtest'])}")
    return m.forecast(segment, horizon, model)


@app.get("/models/metrics")
def model_metrics():
    out = {}
    if state.get("delay"):
        p = MODEL_DIR / "delay" / "metrics.json"
        if p.exists():
            import json
            out["delay"] = json.loads(p.read_text())
    if state.get("demand"):
        out["demand"] = state["demand"].meta["backtest"]
    return out
