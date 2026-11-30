# ✈️ AirOps ML

**Machine learning for airline operations: disruption-risk scoring and passenger demand forecasting, served as a REST API.**

| Module | Business question | Approach |
|---|---|---|
| **Disruption risk** | *Which flights on tomorrow's schedule are likely to be cancelled, diverted or arrive 15+ min late?* | GPU XGBoost on 5.8M US DOT flights. Uses only features known at scheduling time, isotonic calibration and per-flight SHAP explanations |
| **Demand forecasting** | *How many passengers will each market segment carry over the next 12 months?* | Seasonal-naive vs Holt-Winters vs a global XGBoost growth model vs an ensemble, compared with a rolling-origin backtest. Gives 80% prediction intervals |

```mermaid
flowchart LR
  A[US DOT flights<br/>5.8M rows] --> B[Schedule features<br/>congestion · aircraft rotation · holidays]
  B --> C[XGBoost GPU<br/>+ isotonic calibration]
  D[SFO monthly<br/>passengers] --> E[Backtest 4 models<br/>rolling origin]
  E --> F[Best model +<br/>80% intervals]
  C --> G[FastAPI]
  F --> G
  G --> H[/predict/delay<br/>/forecast/demand/]
```

## Results

Trained on a Colab GPU (XGBoost, 3.76M training flights, 20 s). All numbers are on data the models never saw.

### Disruption risk: held-out test of 1.04M flights (late Sep + Nov–Dec 2015)

| Metric | XGBoost model | Route-history baseline |
|---|---|---|
| ROC-AUC | **0.655** | 0.561 |
| PR-AUC (base rate 0.19) | **0.341** | 0.218 |
| Brier score (lower is better) | **0.1435** | 0.1530 |
| Top-decile lift | **2.11×** | – |

- The riskiest 10% of scheduled flights are disrupted **2.1× as often** as the average flight. That makes them a useful shortlist for crew-reserve and rebooking planning.
- PR-AUC is **56% higher** than a naive "how often is this route late" baseline.
- The model uses only schedule-time information. Models that also use actual departure delay score much higher, but that information only exists once the flight has left.

**What drives risk** (mean |SHAP| on 50k test flights):

| Rank | Feature | Meaning |
|---|---|---|
| 1 | `turnaround_min` | Scheduled buffer since the aircraft's previous arrival. Tight turns propagate delays |
| 2 | `dep_min_of_day` | Later departures inherit the network's accumulated delays |
| 3 | `leg_of_day` | Later legs of an aircraft's day carry more accumulated risk |
| 4 | `airline` | Carrier operating practices |
| 5 | `origin` | Airport-level congestion and weather exposure |

The top three drivers are all **aircraft-rotation features**, which confirms that delay propagation through the schedule matters more than any single route or airport.

### Demand forecasting: rolling-origin backtest (4 origins × 12-month horizon, 8 world regions, data to Aug 2026)

| Model | WAPE, per region | WAPE, total traffic |
|---|---|---|
| seasonal_naive (same month last year) | 0.049 | 0.034 |
| holt_winters (post-COVID fit) | 0.046 | 0.029 |
| xgb_global (YoY-growth model) | 0.043 | 0.030 |
| **ensemble** ⭐ (deployed) | **0.038** | **0.021** |

- The deployed ensemble forecasts total monthly traffic 12 months ahead to within about **2%**, and each region to within about **4%**.
- That's **22% better per region and 39% better on total traffic** than the seasonal-naive baseline.
- Forecasts ship with empirical 80% prediction intervals taken from backtest errors.

## Design decisions

**No leakage.** The delay model never sees actual departure times, taxi times or delay causes. It only uses what an airline knows when the schedule is published: route, clock time, calendar, distance to the nearest holiday, and congestion and rotation features computed from the *scheduled* timetable:
- `origin_hour_deps` / `dest_hour_arrs`: how busy the airport is in that hour
- `leg_of_day`: which leg of the aircraft's day this is. Delays propagate, so late legs inherit earlier problems
- `turnaround_min`: scheduled buffer since the same aircraft's previous arrival

**Honest evaluation.** The split is chronological (train Jan–Aug → validate on Sep → test on the rest of the year, including the Nov–Dec holiday peak), so the model never trains on the future. Every model is compared against a naive route-history baseline, because a score alone means nothing.

**Calibrated probabilities.** Isotonic regression on the validation period means "0.40" really means about a 40% disruption rate, which matters if ops teams use the score to plan crew reserves or rebooking.

**Explainability.** Each prediction returns its top three drivers (TreeSHAP), e.g. *"late departure time increases risk; low-congestion origin decreases risk"*, so business teams can see why a flight is scored as it is.

**COVID is a structural break.** In demand forecasting, Holt-Winters is fitted only on the post-COVID regime. The XGBoost model predicts year-over-year growth with explicit COVID flags, so it can learn the recovery without treating 2020 as normal seasonality.

## Quick start

### 1. Train (Google Colab, GPU)
Open `notebooks/AirOps_ML_Colab.ipynb` in Colab, choose a GPU runtime, and run all cells. It downloads both datasets, explores them, trains, evaluates and exports `models.zip`.

### 2. Or train locally
```bash
pip install -e ".[api,dev]"
python -m airops.delay  --flights path/to/flights.csv      --out models/delay
python -m airops.demand --data    data/sfo_passengers.csv  --out models/demand
```
Data: [US DOT 2015 Flight Delays (Kaggle)](https://www.kaggle.com/datasets/usdot/flight-delays) · [SFO Air Traffic Passenger Statistics (DataSF)](https://data.sfgov.org/Transportation/Air-Traffic-Passenger-Statistics/rkru-6vcg)

### 3. Serve
Trained models are already in `models/`, so you can start the API straight away.

**Windows (PowerShell):**
```powershell
.\run_api.ps1        # installs dependencies on first run, then starts the server
```

**macOS / Linux:**
```bash
pip install -r requirements.txt && pip install -e . --no-deps
uvicorn api.main:app --reload
```

**Docker:**
```bash
docker build -t airops-ml . && docker run -p 8000:8000 airops-ml
```

Open http://localhost:8000/docs, expand **POST /predict/delay**, click **Try it out** (a valid example is pre-filled) and then **Execute**. Check http://localhost:8000/health: it should show both models as `true`.

```bash
curl -X POST localhost:8000/predict/delay -H "Content-Type: application/json" -d '{
  "date": "2015-12-23", "airline": "AA", "origin": "ORD", "dest": "LGA",
  "sched_dep": "18:30", "sched_arr": "21:45", "scheduled_time": 135, "distance": 733}'
```
```jsonc
// real output from the trained model
{"disruption_probability": 0.2141, "risk_band": "medium", "flagged": true,
 "network_base_rate": 0.2229,
 "top_drivers": [
   {"feature": "dest", "value": "LGA", "effect": "increases risk", "shap": 0.3151},
   {"feature": "dep_min_of_day", "value": 1110.0, "effect": "increases risk", "shap": 0.2754},
   {"feature": "turnaround_min", "value": 46.0, "effect": "decreases risk", "shap": -0.1526}]}
```
The same flight scheduled at 06:00 scores **0.095**: early flights haven't yet absorbed the day's delays.
```bash
curl "localhost:8000/forecast/demand?segment=Asia&horizon=6"
```

| Endpoint | Purpose |
|---|---|
| `GET /health` | liveness + which models are loaded |
| `POST /predict/delay` | score one flight, with explanation |
| `POST /predict/delay/batch` | score up to 5,000 flights (e.g. tomorrow's schedule) |
| `GET /forecast/segments` | available market segments |
| `GET /forecast/demand` | 1–12 month forecast with 80% interval + recent actuals |
| `GET /models/metrics` | evaluation metrics of the deployed models |

### 4. Test
```bash
python tests/make_synthetic.py            # small files with the real schemas
python -m airops.delay  --flights data/synthetic/flights.csv
python -m airops.demand --data data/synthetic/sfo_passengers.csv
pytest -q
```
CI (GitHub Actions) runs this smoke-train and the API tests on every push.

## Project layout
```
src/airops/delay.py    features, training, evaluation, DelayPredictor
src/airops/demand.py   loaders, 4 forecasting models, backtest, DemandForecaster
api/main.py            FastAPI service (pydantic validation)
notebooks/             Colab training + evaluation notebook
tests/                 synthetic-data generator + API tests
Dockerfile             slim CPU serving image, non-root, healthcheck
```

## Adapting to a real airline
The pipeline needs only a schedule (date, carrier, origin, destination, scheduled times, tail) and an outcome, which any reservation or flight-ops system has. For a Dhaka-based network the obvious extra features are **weather** (winter fog at DAC, monsoon), **slot congestion at DAC**, and **booking-curve signals** for demand (seats sold N days before departure), which would also enable no-show and overbooking models.

## Limitations
- The 2015 US data has no weather features. Adding METAR/NOAA weather is the biggest expected gain. Early stopping at 134 trees shows the schedule-only features are nearly saturated.
- October 2015 is excluded because the source uses numeric airport IDs that month.
- SFO airport traffic stands in for airline network demand. A real deployment would forecast per route and per fare class from the airline's own bookings.
