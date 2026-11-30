"""API tests. Run after training (synthetic or real):

    python tests/make_synthetic.py && python -m airops.delay --flights data/synthetic/flights.csv \
        && python -m airops.demand --data data/synthetic/sfo_passengers.csv && pytest -q
"""
from fastapi.testclient import TestClient

from api.main import app

FLIGHT = {
    "date": "2015-12-23", "airline": "aa", "origin": "ORD", "dest": "LAX",
    "sched_dep": "17:45", "sched_arr": "20:05", "scheduled_time": 260, "distance": 1744,
}


def client():
    return TestClient(app)


def test_health():
    with client() as c:
        r = c.get("/health")
        assert r.status_code == 200
        assert r.json()["models"] == {"delay": True, "demand": True}


def test_predict_delay():
    with client() as c:
        r = c.post("/predict/delay", json=FLIGHT)
        assert r.status_code == 200, r.text
        body = r.json()
        assert 0 <= body["disruption_probability"] <= 1
        assert body["risk_band"] in {"low", "medium", "high"}
        assert len(body["top_drivers"]) == 3


def test_unknown_airport_still_scores():
    with client() as c:
        r = c.post("/predict/delay", json={**FLIGHT, "origin": "DAC", "dest": "CXB"})
        assert r.status_code == 200


def test_bad_time_rejected():
    with client() as c:
        r = c.post("/predict/delay", json={**FLIGHT, "sched_dep": "25:00"})
        assert r.status_code == 422


def test_batch():
    with client() as c:
        r = c.post("/predict/delay/batch", json=[FLIGHT, {**FLIGHT, "sched_dep": "06:10"}])
        assert r.status_code == 200 and len(r.json()) == 2


def test_late_evening_riskier_than_early_morning():
    with client() as c:
        early = c.post("/predict/delay", json={**FLIGHT, "sched_dep": "06:00", "sched_arr": "08:20"}).json()
        late = c.post("/predict/delay", json={**FLIGHT, "sched_dep": "21:00", "sched_arr": "23:20"}).json()
        assert late["disruption_probability"] >= early["disruption_probability"]


def test_demand_forecast():
    with client() as c:
        segs = c.get("/forecast/segments").json()["segments"]
        r = c.get("/forecast/demand", params={"segment": segs[0], "horizon": 6})
        assert r.status_code == 200
        fc = r.json()["forecast"]
        assert len(fc) == 6
        assert all(f["lo80"] <= f["yhat"] <= f["hi80"] for f in fc)


def test_unknown_segment_404():
    with client() as c:
        assert c.get("/forecast/demand", params={"segment": "Mars"}).status_code == 404
