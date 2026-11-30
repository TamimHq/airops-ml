"""Flight disruption-risk model.

Predicts P(flight is disrupted) where disrupted = cancelled OR diverted OR
arrives >= 15 minutes late (the US DOT on-time definition).

Only information known *at scheduling time* is used as features — no actual
departure times, taxi times or delay causes — so the model can score
tomorrow's schedule, not just explain yesterday's.

Data: US DOT 2015 Flight Delays and Cancellations (Kaggle: usdot/flight-delays).

Usage:
    python -m airops.delay --flights data/flight-delays/flights.csv --out models/delay
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb
from pandas.tseries.holiday import USFederalHolidayCalendar

from .utils import detect_device, load_json, save_json

# scikit-learn (and therefore scipy) is imported only inside train(), so the
# API can serve predictions without it — useful where scipy DLLs are blocked.

RAW_COLS = [
    "YEAR", "MONTH", "DAY", "AIRLINE", "FLIGHT_NUMBER", "TAIL_NUMBER",
    "ORIGIN_AIRPORT", "DESTINATION_AIRPORT", "SCHEDULED_DEPARTURE",
    "SCHEDULED_ARRIVAL", "SCHEDULED_TIME", "DISTANCE", "ARRIVAL_DELAY",
    "DIVERTED", "CANCELLED",
]

CAT_FEATURES = ["airline", "origin", "dest", "route"]
NUM_FEATURES = [
    "month", "day_of_month", "day_of_week", "day_of_year",
    "dep_hour", "dep_min_of_day", "arr_hour",
    "scheduled_time", "distance", "days_to_holiday",
    # schedule-derived congestion / aircraft-rotation features
    "origin_hour_deps", "dest_hour_arrs", "origin_day_deps",
    "leg_of_day", "tail_legs_today", "turnaround_min",
]
FEATURES = NUM_FEATURES + CAT_FEATURES
SCHEDULE_FEATURES = [
    "origin_hour_deps", "dest_hour_arrs", "origin_day_deps",
    "leg_of_day", "tail_legs_today", "turnaround_min",
]

DELAY_THRESHOLD_MIN = 15


# --------------------------------------------------------------------------
# Loading
# --------------------------------------------------------------------------
def load_flights(path: str | Path) -> pd.DataFrame:
    """Load the raw DOT file into a tidy, canonical frame."""
    t0 = time.time()
    df = pd.read_csv(
        path,
        usecols=RAW_COLS,
        dtype={
            "AIRLINE": "string", "TAIL_NUMBER": "string",
            "ORIGIN_AIRPORT": "string", "DESTINATION_AIRPORT": "string",
        },
        low_memory=False,
    )
    # Known quirk: October 2015 uses numeric airport IDs instead of IATA codes.
    iata = df["ORIGIN_AIRPORT"].str.fullmatch(r"[A-Z]{3}") & df[
        "DESTINATION_AIRPORT"
    ].str.fullmatch(r"[A-Z]{3}")
    iata = iata.fillna(False).astype(bool)
    n_drop = int((~iata).sum())
    df = df[iata]

    out = pd.DataFrame(
        {
            "date": pd.to_datetime(
                dict(year=df["YEAR"], month=df["MONTH"], day=df["DAY"])
            ),
            "airline": df["AIRLINE"].astype(str),
            "flight_number": df["FLIGHT_NUMBER"],
            "tail_number": df["TAIL_NUMBER"],
            "origin": df["ORIGIN_AIRPORT"].astype(str),
            "dest": df["DESTINATION_AIRPORT"].astype(str),
            "sched_dep": df["SCHEDULED_DEPARTURE"].astype(int),
            "sched_arr": df["SCHEDULED_ARRIVAL"].astype(int),
            "scheduled_time": df["SCHEDULED_TIME"].astype(float),
            "distance": df["DISTANCE"].astype(float),
            "arrival_delay": df["ARRIVAL_DELAY"].astype(float),
            "cancelled": df["CANCELLED"].astype("int8"),
            "diverted": df["DIVERTED"].astype("int8"),
        }
    ).reset_index(drop=True)
    out["disrupted"] = (
        (out["cancelled"] == 1)
        | (out["diverted"] == 1)
        | (out["arrival_delay"] >= DELAY_THRESHOLD_MIN)
    ).astype("int8")
    print(
        f"Loaded {len(out):,} flights in {time.time() - t0:.0f}s "
        f"(dropped {n_drop:,} rows with non-IATA airport codes)"
    )
    return out


# --------------------------------------------------------------------------
# Features
# --------------------------------------------------------------------------
def hhmm_to_min(x) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    return (x // 100) * 60 + (x % 100)


def _holidays_near(dates: pd.Series) -> np.ndarray:
    pad = pd.Timedelta(days=60)
    hol = USFederalHolidayCalendar().holidays(
        start=dates.min() - pad, end=dates.max() + pad
    )
    hol = hol.values.astype("datetime64[D]").astype(np.int64)
    d = dates.values.astype("datetime64[D]").astype(np.int64)
    idx = np.clip(np.searchsorted(hol, d), 1, len(hol) - 1)
    return np.minimum(np.abs(d - hol[idx - 1]), np.abs(hol[idx] - d)).astype(float)


def add_base_features(df: pd.DataFrame) -> pd.DataFrame:
    """Calendar, clock and route features — computable for a single flight."""
    df = df.copy()
    d = pd.to_datetime(df["date"])
    df["date"] = d
    df["month"] = d.dt.month
    df["day_of_month"] = d.dt.day
    df["day_of_week"] = d.dt.dayofweek + 1  # 1 = Monday (DOT convention)
    df["day_of_year"] = d.dt.dayofyear
    dep_min = hhmm_to_min(df["sched_dep"])
    arr_min = hhmm_to_min(df["sched_arr"])
    df["dep_min_of_day"] = dep_min
    df["dep_hour"] = np.clip(dep_min // 60, 0, 23).astype(int)
    df["arr_hour"] = np.clip(arr_min // 60, 0, 23).astype(int)
    df["_arr_min"] = arr_min
    df["days_to_holiday"] = _holidays_near(d)
    df["route"] = df["origin"].astype(str) + "-" + df["dest"].astype(str)
    return df


def add_schedule_features(df: pd.DataFrame) -> pd.DataFrame:
    """Congestion and aircraft-rotation features from the full day's schedule.

    These use the *published schedule* (including flights that were later
    cancelled), which an airline knows in advance — so no leakage.
    """
    df = df.copy()
    df["origin_hour_deps"] = df.groupby(["origin", "date", "dep_hour"])[
        "month"
    ].transform("size")
    df["dest_hour_arrs"] = df.groupby(["dest", "date", "arr_hour"])[
        "month"
    ].transform("size")
    df["origin_day_deps"] = df.groupby(["origin", "date"])["month"].transform("size")

    # Aircraft rotation: which leg of the day is this for the tail, and how
    # much scheduled buffer is there since the same aircraft's previous arrival?
    df["leg_of_day"] = np.nan
    df["tail_legs_today"] = np.nan
    df["turnaround_min"] = np.nan
    has_tail = df["tail_number"].notna()
    if has_tail.any():
        t = df.loc[has_tail, ["tail_number", "date", "dep_min_of_day", "_arr_min"]]
        t = t.sort_values(["tail_number", "date", "dep_min_of_day"])
        g = t.groupby(["tail_number", "date"], sort=False)
        leg = g.cumcount() + 1
        legs = g["dep_min_of_day"].transform("size")
        prev_arr = g["_arr_min"].shift(1)
        turn = t["dep_min_of_day"] - prev_arr
        turn = turn.where(turn >= 0)
        df.loc[t.index, "leg_of_day"] = leg.astype(float)
        df.loc[t.index, "tail_legs_today"] = legs.astype(float)
        df.loc[t.index, "turnaround_min"] = turn.astype(float)
    return df


def build_lookups(train: pd.DataFrame) -> dict:
    """Typical congestion values, used to fill schedule features at inference
    time when the caller does not supply them."""

    def med(keys, col):
        s = train.groupby(keys)[col].median()
        return {"|".join(map(str, k if isinstance(k, tuple) else (k,))): float(v)
                for k, v in s.items()}

    return {
        "origin_hour_deps": med(["origin", "dep_hour"], "origin_hour_deps"),
        "dest_hour_arrs": med(["dest", "arr_hour"], "dest_hour_arrs"),
        "origin_day_deps": med(["origin", "day_of_week"], "origin_day_deps"),
        "global": {c: float(train[c].median()) for c in SCHEDULE_FEATURES},
    }


def fill_schedule_from_lookups(df: pd.DataFrame, lookups: dict) -> pd.DataFrame:
    df = df.copy()
    keyed = {
        "origin_hour_deps": ("origin", "dep_hour"),
        "dest_hour_arrs": ("dest", "arr_hour"),
        "origin_day_deps": ("origin", "day_of_week"),
    }
    for col in SCHEDULE_FEATURES:
        if col not in df:
            df[col] = np.nan
        df[col] = pd.to_numeric(df[col], errors="coerce")
        miss = df[col].isna()
        if col in keyed and miss.any():
            a, b = keyed[col]
            keys = df.loc[miss, a].astype(str) + "|" + df.loc[miss, b].astype(int).astype(str)
            df.loc[miss, col] = keys.map(lookups[col]).astype(float)
        df[col] = df[col].fillna(lookups["global"][col])
    return df


def to_model_frame(df: pd.DataFrame, categories: dict) -> pd.DataFrame:
    X = pd.DataFrame(index=df.index)
    for c in NUM_FEATURES:
        X[c] = pd.to_numeric(df[c], errors="coerce").astype("float32")
    for c in CAT_FEATURES:
        s = df[c].astype(str)
        s = s.where(s.isin(categories[c]))  # unseen airport/route -> missing
        X[c] = pd.Categorical(s, categories=categories[c])
    return X[FEATURES]


# --------------------------------------------------------------------------
# Training
# --------------------------------------------------------------------------
def time_split(df: pd.DataFrame, train_frac=0.70, valid_frac=0.10):
    """Chronological split by calendar date — never train on the future."""
    dates = np.sort(df["date"].unique())
    t_end = dates[int(len(dates) * train_frac) - 1]
    v_end = dates[int(len(dates) * (train_frac + valid_frac)) - 1]
    tr = df[df["date"] <= t_end]
    va = df[(df["date"] > t_end) & (df["date"] <= v_end)]
    te = df[df["date"] > v_end]
    return tr, va, te


def _metrics(y, p) -> dict:
    from sklearn.metrics import (average_precision_score, brier_score_loss,
                                 log_loss, roc_auc_score)
    return {
        "roc_auc": float(roc_auc_score(y, p)),
        "pr_auc": float(average_precision_score(y, p)),
        "brier": float(brier_score_loss(y, p)),
        "log_loss": float(log_loss(y, np.clip(p, 1e-6, 1 - 1e-6))),
    }


def train(
    flights_csv: str | Path,
    out_dir: str | Path = "models/delay",
    sample_frac: float | None = None,
    device: str = "auto",
    n_estimators: int = 3000,
    seed: int = 42,
) -> dict:
    import joblib
    from sklearn.isotonic import IsotonicRegression
    from sklearn.metrics import f1_score, precision_score, recall_score

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    device = detect_device(device)
    print(f"Training on device: {device}")

    df = load_flights(flights_csv)
    df = add_base_features(df)
    df = add_schedule_features(df)  # on the FULL schedule, before sampling

    tr, va, te = time_split(df)
    if sample_frac:
        tr = tr.sample(frac=sample_frac, random_state=seed)
    print(
        f"Split  train {len(tr):,} ({tr.date.min():%d %b}–{tr.date.max():%d %b})"
        f" | valid {len(va):,} ({va.date.min():%d %b}–{va.date.max():%d %b})"
        f" | test {len(te):,} ({te.date.min():%d %b}–{te.date.max():%d %b})"
    )

    categories = {c: sorted(tr[c].astype(str).unique().tolist()) for c in CAT_FEATURES}
    Xtr, Xva, Xte = (to_model_frame(d, categories) for d in (tr, va, te))
    ytr, yva, yte = (d["disrupted"].values for d in (tr, va, te))

    dtrain = xgb.QuantileDMatrix(Xtr, ytr, enable_categorical=True)
    dvalid = xgb.QuantileDMatrix(Xva, yva, ref=dtrain, enable_categorical=True)
    params = {
        "objective": "binary:logistic",
        "eval_metric": ["auc", "aucpr"],
        "tree_method": "hist",
        "device": device,
        "learning_rate": 0.08,
        "max_depth": 8,
        "min_child_weight": 50,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "reg_lambda": 2.0,
        "max_cat_to_onehot": 1,
        "max_cat_threshold": 64,
        "seed": seed,
    }
    t0 = time.time()
    booster = xgb.train(
        params,
        dtrain,
        num_boost_round=n_estimators,
        evals=[(dtrain, "train"), (dvalid, "valid")],
        early_stopping_rounds=100,
        verbose_eval=100,
    )
    train_secs = time.time() - t0
    print(f"Trained {booster.best_iteration + 1} trees in {train_secs:.0f}s")

    it = (0, booster.best_iteration + 1)
    p_va_raw = booster.predict(xgb.DMatrix(Xva, enable_categorical=True), iteration_range=it)
    p_te_raw = booster.predict(xgb.DMatrix(Xte, enable_categorical=True), iteration_range=it)

    # Probability calibration on the validation month.
    calibrator = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1)
    calibrator.fit(p_va_raw, yva)
    p_va = calibrator.predict(p_va_raw)
    p_te = calibrator.predict(p_te_raw)

    # Decision threshold that maximises F1 on validation.
    grid = np.linspace(0.05, 0.8, 76)
    f1s = [f1_score(yva, p_va >= t, zero_division=0) for t in grid]
    thr = float(grid[int(np.argmax(f1s))])

    # Naive baseline: historical disruption rate of the route (fallback airline).
    route_rate = tr.groupby("route")["disrupted"].mean()
    airline_rate = tr.groupby("airline")["disrupted"].mean()
    p_base = te["route"].map(route_rate).fillna(te["airline"].map(airline_rate))
    p_base = p_base.fillna(tr["disrupted"].mean()).values

    base_rate = float(ytr.mean())
    order = np.argsort(-p_te)
    top10 = order[: max(1, len(order) // 10)]
    metrics = {
        "device": device,
        "n_train": int(len(tr)), "n_valid": int(len(va)), "n_test": int(len(te)),
        "test_period": f"{te.date.min():%Y-%m-%d} to {te.date.max():%Y-%m-%d}",
        "train_base_rate": base_rate,
        "test_base_rate": float(yte.mean()),
        "best_iteration": int(booster.best_iteration + 1),
        "train_seconds": round(train_secs, 1),
        "test_model_raw": _metrics(yte, p_te_raw),
        "test_model_calibrated": _metrics(yte, p_te),
        "test_baseline_route_rate": _metrics(yte, p_base),
        "threshold": thr,
        "test_at_threshold": {
            "precision": float(precision_score(yte, p_te >= thr, zero_division=0)),
            "recall": float(recall_score(yte, p_te >= thr, zero_division=0)),
            "f1": float(f1_score(yte, p_te >= thr, zero_division=0)),
            "flagged_share": float((p_te >= thr).mean()),
        },
        "top_decile_lift": float(yte[top10].mean() / max(yte.mean(), 1e-9)),
    }

    # Global explainability via TreeSHAP contributions (built into XGBoost).
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(Xte), size=min(50_000, len(Xte)), replace=False)
    contrib = booster.predict(
        xgb.DMatrix(Xte.iloc[idx], enable_categorical=True),
        pred_contribs=True, iteration_range=it,
    )[:, :-1]
    importance = (
        pd.DataFrame({"feature": FEATURES, "mean_abs_shap": np.abs(contrib).mean(0)})
        .sort_values("mean_abs_shap", ascending=False)
        .reset_index(drop=True)
    )

    # ---- persist ----
    booster.save_model(out / "model.ubj")
    meta = {
        "features": FEATURES,
        "cat_features": CAT_FEATURES,
        "categories": categories,
        "best_iteration": int(booster.best_iteration + 1),
        "threshold": thr,
        "base_rate": base_rate,
        "lookups": build_lookups(tr),
        "definition": "cancelled OR diverted OR arrival delay >= 15 min",
    }
    joblib.dump({"calibrator": calibrator, "meta": meta}, out / "bundle.joblib")
    export_serving_files(calibrator, meta, out)
    save_json(metrics, out / "metrics.json")
    importance.to_csv(out / "feature_importance.csv", index=False)
    pd.DataFrame(
        {
            "date": te["date"].values, "airline": te["airline"].values,
            "origin": te["origin"].values, "dep_hour": te["dep_hour"].values,
            "y": yte, "p": p_te, "p_raw": p_te_raw, "p_baseline": p_base,
        }
    ).to_parquet(out / "test_predictions.parquet", index=False)

    _print_summary(metrics)
    return metrics


def _print_summary(m: dict) -> None:
    c, b = m["test_model_calibrated"], m["test_baseline_route_rate"]
    print("\n=== Delay-risk model — held-out test period", m["test_period"], "===")
    print(f"ROC-AUC  model {c['roc_auc']:.3f} | route-rate baseline {b['roc_auc']:.3f}")
    print(f"PR-AUC   model {c['pr_auc']:.3f} | baseline {b['pr_auc']:.3f} | base rate {m['test_base_rate']:.3f}")
    print(f"Brier    model {c['brier']:.4f} | baseline {b['brier']:.4f}")
    print(f"Top-decile lift: {m['top_decile_lift']:.2f}x")
    t = m["test_at_threshold"]
    print(f"@thr {m['threshold']:.2f}: precision {t['precision']:.3f} recall {t['recall']:.3f} f1 {t['f1']:.3f}")


# --------------------------------------------------------------------------
# Inference
# --------------------------------------------------------------------------
def export_serving_files(calibrator, meta: dict, out_dir: str | Path) -> None:
    """Write meta + isotonic calibration as plain JSON so serving needs no sklearn."""
    out = Path(out_dir)
    save_json(meta, out / "meta.json")
    save_json({"x": [float(v) for v in calibrator.X_thresholds_],
               "y": [float(v) for v in calibrator.y_thresholds_]},
              out / "calibration.json")


class DelayPredictor:
    """Loads trained artifacts and scores flights (used by the API)."""

    def __init__(self, model_dir: str | Path = "models/delay"):
        model_dir = Path(model_dir)
        self.booster = xgb.Booster()
        self.booster.load_model(model_dir / "model.ubj")
        self.booster.set_param({"device": "cpu"})
        if (model_dir / "calibration.json").exists():
            self.meta = load_json(model_dir / "meta.json")
            cal = load_json(model_dir / "calibration.json")
            x, y = np.asarray(cal["x"]), np.asarray(cal["y"])
        else:  # older artifacts: fall back to the pickled sklearn bundle
            import joblib
            bundle = joblib.load(model_dir / "bundle.joblib")
            self.meta = bundle["meta"]
            x, y = bundle["calibrator"].X_thresholds_, bundle["calibrator"].y_thresholds_
        # Same as IsotonicRegression(out_of_bounds="clip").predict
        self._calibrate = lambda p: np.interp(p, x, y)
        self.it = (0, self.meta["best_iteration"])

    def _frame(self, records: list[dict]) -> pd.DataFrame:
        df = pd.DataFrame(records)
        if "tail_number" not in df:
            df["tail_number"] = None
        df = add_base_features(df)
        df = fill_schedule_from_lookups(df, self.meta["lookups"])
        return to_model_frame(df, self.meta["categories"])

    def predict(self, records: list[dict], top_k: int = 3) -> list[dict]:
        X = self._frame(records)
        dm = xgb.DMatrix(X, enable_categorical=True)
        raw = self.booster.predict(dm, iteration_range=self.it)
        prob = self._calibrate(raw)
        contrib = self.booster.predict(dm, pred_contribs=True, iteration_range=self.it)[:, :-1]
        base = self.meta["base_rate"]
        results = []
        for i in range(len(X)):
            p = float(prob[i])
            band = "low" if p < 0.75 * base else "medium" if p < 1.5 * base else "high"
            top = np.argsort(-np.abs(contrib[i]))[:top_k]
            drivers = [
                {
                    "feature": FEATURES[j],
                    "value": _jsonable(X.iloc[i, j]),
                    "effect": "increases risk" if contrib[i, j] > 0 else "decreases risk",
                    "shap": round(float(contrib[i, j]), 4),
                }
                for j in top
            ]
            results.append(
                {
                    "disruption_probability": round(p, 4),
                    "risk_band": band,
                    "flagged": bool(p >= self.meta["threshold"]),
                    "network_base_rate": round(base, 4),
                    "top_drivers": drivers,
                }
            )
        return results


def _jsonable(v):
    if pd.isna(v):
        return None
    if isinstance(v, (np.floating, float)):
        return round(float(v), 2)
    if isinstance(v, (np.integer, int)):
        return int(v)
    return str(v)


def main():
    ap = argparse.ArgumentParser(description="Train the flight disruption-risk model")
    ap.add_argument("--flights", required=True, help="path to flights.csv")
    ap.add_argument("--out", default="models/delay")
    ap.add_argument("--sample-frac", type=float, default=None,
                    help="subsample the training set for a quick run, e.g. 0.2")
    ap.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    ap.add_argument("--n-estimators", type=int, default=3000)
    a = ap.parse_args()
    train(a.flights, a.out, a.sample_frac, a.device, a.n_estimators)


if __name__ == "__main__":
    main()
