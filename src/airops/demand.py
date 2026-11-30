"""Passenger demand forecasting.

Forecasts monthly passenger volume per market segment (default: world region,
e.g. Asia / Europe / US domestic) 12 months ahead, and compares three models
under a rolling-origin backtest:

  * seasonal_naive  – same month last year (the bar every model must clear)
  * holt_winters    – damped-trend exponential smoothing on log volume,
                      fitted on the post-COVID regime only
  * xgb_global      – one gradient-boosted model across all segments that
                      predicts year-over-year growth, forecast recursively
  * ensemble        – mean of holt_winters and xgb_global

Data: San Francisco International Airport monthly passenger statistics
(DataSF "Air Traffic Passenger Statistics", rkru-6vcg; also on Kaggle).
SFO is a proxy for an airline network: segments behave like an airline's
route groups (domestic, Asia, Middle East, ...).

Usage:
    python -m airops.demand --data data/sfo_passengers.csv --out models/demand
"""
from __future__ import annotations

import argparse
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb

from .utils import save_json

COVID_START = pd.Timestamp("2020-03-01")
COVID_END = pd.Timestamp("2021-12-01")
POST_COVID_MIN_MONTHS = 24
TOTAL = "All segments"
MODELS = ["seasonal_naive", "holt_winters", "xgb_global", "ensemble"]


# --------------------------------------------------------------------------
# Loading
# --------------------------------------------------------------------------
def _norm(c: str) -> str:
    return c.strip().lower().replace(" ", "_").replace("/", "_")


def load_sfo(path: str | Path, segment_col: str = "geo_region",
             min_recent_monthly: float = 5_000) -> pd.DataFrame:
    """Return a long frame: date | segment | y  (monthly passengers)."""
    df = pd.read_csv(path, low_memory=False)
    df.columns = [_norm(c) for c in df.columns]
    if "activity_period" not in df:
        raise ValueError(f"No activity_period column. Columns: {list(df.columns)}")
    period = df["activity_period"].astype(str).str.replace(r"\D", "", regex=True).str[:6]
    df["date"] = pd.to_datetime(period, format="%Y%m")
    df["passenger_count"] = pd.to_numeric(
        df["passenger_count"].astype(str).str.replace(",", ""), errors="coerce"
    ).fillna(0)
    df["segment"] = df[segment_col].astype(str).str.strip()

    m = df.groupby(["segment", "date"])["passenger_count"].sum().rename("y").reset_index()
    total = m.groupby("date")["y"].sum().reset_index().assign(segment=TOTAL)
    m = pd.concat([m, total], ignore_index=True)

    # complete monthly grid inside each segment's span
    out = []
    last = m["date"].max()
    for seg, g in m.groupby("segment"):
        idx = pd.date_range(g["date"].min(), g["date"].max(), freq="MS")
        s = g.set_index("date")["y"].reindex(idx, fill_value=0.0)
        recent = s[s.index > last - pd.DateOffset(months=12)]
        if s.index.max() < last or len(s) < 60 or recent.mean() < min_recent_monthly:
            continue
        out.append(pd.DataFrame({"date": s.index, "segment": seg, "y": s.values}))
    res = pd.concat(out, ignore_index=True).sort_values(["segment", "date"])
    print(f"Loaded {res.segment.nunique()} segments, "
          f"{res.date.min():%Y-%m} to {res.date.max():%Y-%m}: {sorted(res.segment.unique())}")
    return res.reset_index(drop=True)


# --------------------------------------------------------------------------
# Models
# --------------------------------------------------------------------------
def _future_index(last: pd.Timestamp, h: int) -> pd.DatetimeIndex:
    return pd.date_range(last + pd.DateOffset(months=1), periods=h, freq="MS")


def seasonal_naive(y: pd.Series, h: int) -> np.ndarray:
    return np.resize(y.values[-12:], h).astype(float)


def holt_winters(y: pd.Series, h: int) -> np.ndarray:
    """Damped Holt-Winters on log1p(y). If enough post-COVID history exists,
    fit only on it — the pandemic is a structural break, not seasonality."""
    post = y[y.index > COVID_END]
    hist = post if len(post) >= POST_COVID_MIN_MONTHS else y[y.index < COVID_START]
    if len(hist) < 24:
        hist = y
    from statsmodels.tsa.holtwinters import ExponentialSmoothing  # training only
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            fit = ExponentialSmoothing(
                np.log1p(hist.values), trend="add", damped_trend=True,
                seasonal="add", seasonal_periods=12, initialization_method="estimated",
            ).fit(optimized=True)
        fc = np.expm1(fit.forecast(h))
        if not np.all(np.isfinite(fc)):
            raise ValueError
        return np.clip(fc, 0, None)
    except Exception:
        return seasonal_naive(y, h)


YOY_LAGS = [1, 2, 3, 6, 12]


def _covid(d: pd.Timestamp) -> int:
    return int(COVID_START <= d <= COVID_END)


def _row_features(logy: dict, d: pd.Timestamp, seg_code: int) -> dict | None:
    """Features to predict yoy(d) = log y(d) - log y(d-12) from info before d."""
    f = {"month": d.month, "segment": seg_code, "covid_now": _covid(d),
         "covid_base": _covid(d - pd.DateOffset(months=12)),
         "covid_base2": _covid(d - pd.DateOffset(months=24))}
    for L in YOY_LAGS:
        a = d - pd.DateOffset(months=L)
        b = a - pd.DateOffset(months=12)
        if a not in logy or b not in logy:
            return None
        f[f"yoy_lag{L}"] = logy[a] - logy[b]
    return f


def _xgb_training_rows(hist: dict[str, pd.Series], seg_codes: dict):
    X, y = [], []
    for seg, s in hist.items():
        logy = dict(zip(s.index, np.log1p(s.values)))
        for d in s.index:
            base = d - pd.DateOffset(months=12)
            if base not in logy:
                continue
            f = _row_features(logy, d, seg_codes[seg])
            if f is None:
                continue
            X.append(f)
            y.append(logy[d] - logy[base])
    return pd.DataFrame(X), np.array(y)


def xgb_global(hist: dict[str, pd.Series], h: int, seed: int = 42) -> dict[str, np.ndarray]:
    seg_codes = {s: i for i, s in enumerate(sorted(hist))}
    X, y = _xgb_training_rows(hist, seg_codes)
    model = xgb.XGBRegressor(
        n_estimators=500, max_depth=4, learning_rate=0.03, subsample=0.9,
        colsample_bytree=0.9, min_child_weight=3, reg_lambda=1.0,
        objective="reg:pseudohubererror", random_state=seed, device="cpu",
    )
    model.fit(X, y)
    cols = list(X.columns)
    out = {}
    for seg, s in hist.items():
        logy = dict(zip(s.index, np.log1p(s.values)))
        preds = []
        for d in _future_index(s.index[-1], h):
            f = _row_features(logy, d, seg_codes[seg])
            base = logy.get(d - pd.DateOffset(months=12))
            if f is None or base is None:  # not enough history -> fall back
                val = np.expm1(base) if base is not None else s.values[-1]
                preds.append(float(val))
                logy[d] = np.log1p(val)
                continue
            yoy = float(model.predict(pd.DataFrame([f])[cols])[0])
            logy[d] = base + yoy
            preds.append(float(np.expm1(logy[d])))
        out[seg] = np.clip(np.array(preds), 0, None)
    return out


def forecast_all(hist: dict[str, pd.Series], h: int) -> dict[str, dict[str, np.ndarray]]:
    """Return {model: {segment: forecast array}}."""
    res = {m: {} for m in MODELS}
    res["xgb_global"] = xgb_global(hist, h)
    for seg, s in hist.items():
        res["seasonal_naive"][seg] = seasonal_naive(s, h)
        res["holt_winters"][seg] = holt_winters(s, h)
        res["ensemble"][seg] = (res["holt_winters"][seg] + res["xgb_global"][seg]) / 2
    return res


# --------------------------------------------------------------------------
# Backtest + training
# --------------------------------------------------------------------------
def _series(df: pd.DataFrame) -> dict[str, pd.Series]:
    return {seg: g.set_index("date")["y"].asfreq("MS") for seg, g in df.groupby("segment")}


def backtest(df: pd.DataFrame, h: int = 12, n_folds: int = 4, step: int = 3) -> pd.DataFrame:
    series = _series(df)
    last = df["date"].max()
    origins = [last - pd.DateOffset(months=h + step * k) for k in range(n_folds)][::-1]
    rows = []
    for o in origins:
        hist = {s: v[v.index <= o] for s, v in series.items() if (v.index <= o).sum() >= 36}
        fc = forecast_all(hist, h)
        fidx = _future_index(o, h)
        for model, per_seg in fc.items():
            for seg, yhat in per_seg.items():
                actual = series[seg].reindex(fidx).values
                for k in range(h):
                    rows.append({"origin": o, "model": model, "segment": seg,
                                 "date": fidx[k], "step": k + 1,
                                 "y": actual[k], "yhat": yhat[k]})
        print(f"  backtest origin {o:%Y-%m} done")
    bt = pd.DataFrame(rows).dropna(subset=["y"])
    bt["abs_err"] = (bt["y"] - bt["yhat"]).abs()
    return bt


def wape(g: pd.DataFrame) -> float:
    return float(g["abs_err"].sum() / max(g["y"].sum(), 1e-9))


def train(data_csv: str | Path, out_dir: str | Path = "models/demand",
          segment_col: str = "geo_region", h: int = 12, n_folds: int = 4) -> dict:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    df = load_sfo(data_csv, segment_col)

    print(f"Rolling-origin backtest: {n_folds} origins x {h}-month horizon")
    bt = backtest(df, h=h, n_folds=n_folds)
    seg_only = bt[bt.segment != TOTAL]
    score = {
        m: {"wape_segments": wape(seg_only[seg_only.model == m]),
            "wape_total": wape(bt[(bt.model == m) & (bt.segment == TOTAL)])}
        for m in MODELS
    }
    best = min(score, key=lambda m: score[m]["wape_segments"])
    by_segment = (bt.groupby(["segment", "model"]).apply(wape, include_groups=False)
                    .rename("wape").reset_index())

    # empirical prediction intervals: relative error quantiles per horizon step
    bt["rel_err"] = (bt["y"] - bt["yhat"]) / bt["yhat"].clip(lower=1)
    q = bt.groupby(["model", "step"])["rel_err"].quantile([0.1, 0.9]).unstack()
    q.columns = ["q10", "q90"]

    # final fit on all data -> next h months
    series = _series(df)
    fc = forecast_all(series, h)
    last = df["date"].max()
    fidx = _future_index(last, h)
    rows = []
    for model, per_seg in fc.items():
        for seg, yhat in per_seg.items():
            for k in range(h):
                q10, q90 = q.loc[(model, k + 1)]
                q10, q90 = min(q10, 0.0), max(q90, 0.0)  # band always contains point
                rows.append({"segment": seg, "date": fidx[k].strftime("%Y-%m-%d"),
                             "model": model, "yhat": round(yhat[k]),
                             "lo80": round(max(0.0, yhat[k] * (1 + q10))),
                             "hi80": round(yhat[k] * (1 + q90))})
    forecasts = pd.DataFrame(rows)

    forecasts.to_csv(out / "forecasts.csv", index=False)
    bt.to_csv(out / "backtest.csv", index=False)
    by_segment.to_csv(out / "backtest_by_segment.csv", index=False)
    df.assign(date=df.date.dt.strftime("%Y-%m-%d")).to_csv(out / "history.csv", index=False)
    meta = {"best_model": best, "horizon": h, "segment_col": segment_col,
            "last_actual": last.strftime("%Y-%m-%d"),
            "segments": sorted(df.segment.unique().tolist()),
            "backtest": score, "n_folds": n_folds}
    save_json(meta, out / "meta.json")

    print("\n=== Demand forecasting — backtest WAPE (lower is better) ===")
    for m in MODELS:
        flag = "  <- best" if m == best else ""
        print(f"{m:15s} segments {score[m]['wape_segments']:.3f} | "
              f"total {score[m]['wape_total']:.3f}{flag}")
    return meta


class DemandForecaster:
    """Serves precomputed forecasts (batch-scored monthly, like production)."""

    def __init__(self, model_dir: str | Path = "models/demand"):
        model_dir = Path(model_dir)
        self.fc = pd.read_csv(model_dir / "forecasts.csv")
        self.hist = pd.read_csv(model_dir / "history.csv")
        with open(model_dir / "meta.json") as f:
            import json
            self.meta = json.load(f)

    def segments(self) -> list[str]:
        return self.meta["segments"]

    def forecast(self, segment: str, horizon: int = 12, model: str | None = None,
                 history_months: int = 24) -> dict:
        model = model or self.meta["best_model"]
        f = self.fc[(self.fc.segment == segment) & (self.fc.model == model)].head(horizon)
        hst = self.hist[self.hist.segment == segment].tail(history_months)
        return {
            "segment": segment, "model": model,
            "backtest_wape": self.meta["backtest"][model]["wape_segments"],
            "history": [{"date": d, "passengers": int(y)} for d, y in zip(hst.date, hst.y)],
            "forecast": f[["date", "yhat", "lo80", "hi80"]].to_dict(orient="records"),
        }


def main():
    ap = argparse.ArgumentParser(description="Train/backtest passenger demand forecasts")
    ap.add_argument("--data", required=True, help="SFO Air Traffic Passenger Statistics CSV")
    ap.add_argument("--out", default="models/demand")
    ap.add_argument("--segment-col", default="geo_region")
    ap.add_argument("--horizon", type=int, default=12)
    ap.add_argument("--folds", type=int, default=4)
    a = ap.parse_args()
    train(a.data, a.out, a.segment_col, a.horizon, a.folds)


if __name__ == "__main__":
    main()
