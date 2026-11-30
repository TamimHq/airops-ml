"""Generate small synthetic files with the SAME schema as the real datasets.

Used for CI / smoke tests so the pipeline can be checked without the 600 MB
Kaggle download. Real results come from the real data (see the notebook).

    python tests/make_synthetic.py --out data/synthetic
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def make_flights(n_per_day: int = 400, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    airports = ["ATL", "ORD", "DFW", "LAX", "DEN", "SFO", "JFK", "SEA", "BOS", "MIA"]
    hub_load = dict(zip(airports, np.linspace(1.6, 0.6, len(airports))))
    airlines = ["AA", "DL", "UA", "WN", "B6", "NK"]
    a_bias = dict(zip(airlines, [0.0, -0.4, 0.1, 0.2, 0.3, 0.6]))
    days = pd.date_range("2015-01-01", "2015-12-31")
    rows = []
    for d in days:
        n = n_per_day
        o = rng.choice(airports, n)
        de = np.array([rng.choice([a for a in airports if a != x]) for x in o])
        al = rng.choice(airlines, n)
        hour = rng.integers(6, 23, n)
        minute = rng.choice([0, 15, 30, 45], n)
        dur = rng.integers(60, 330, n)
        dep = hour * 100 + minute
        arr_min = (hour * 60 + minute + dur) % 1440
        arr = (arr_min // 60) * 100 + arr_min % 60
        tails = rng.choice([f"N{i:03d}{a}" for i in range(60) for a in airlines[:1]], n)
        holiday = d.month == 12 and d.day > 18 or (d.month == 11 and 24 <= d.day <= 29)
        logit = (-1.8 + 0.09 * (hour - 12) + np.array([hub_load[x] for x in o]) * 0.5
                 + np.array([a_bias[x] for x in al]) + (0.7 if holiday else 0)
                 + (0.5 if d.month in (1, 2, 7) else 0) + rng.normal(0, 0.6, n))
        p = 1 / (1 + np.exp(-logit))
        disrupted = rng.random(n) < p
        cancelled = disrupted & (rng.random(n) < 0.08)
        diverted = disrupted & ~cancelled & (rng.random(n) < 0.02)
        arr_delay = np.where(disrupted, rng.gamma(2.0, 25, n) + 15, rng.normal(-5, 8, n))
        arr_delay = np.where(cancelled | diverted, np.nan, arr_delay)
        orig_codes = o if d.month != 10 else np.array([str(10000 + airports.index(x)) for x in o])
        dest_codes = de if d.month != 10 else np.array([str(10000 + airports.index(x)) for x in de])
        rows.append(pd.DataFrame({
            "YEAR": d.year, "MONTH": d.month, "DAY": d.day, "DAY_OF_WEEK": d.dayofweek + 1,
            "AIRLINE": al, "FLIGHT_NUMBER": rng.integers(1, 6000, n), "TAIL_NUMBER": tails,
            "ORIGIN_AIRPORT": orig_codes, "DESTINATION_AIRPORT": dest_codes,
            "SCHEDULED_DEPARTURE": dep, "SCHEDULED_TIME": dur, "DISTANCE": dur * 7.5,
            "SCHEDULED_ARRIVAL": arr, "ARRIVAL_DELAY": arr_delay,
            "DIVERTED": diverted.astype(int), "CANCELLED": cancelled.astype(int),
            "CANCELLATION_REASON": np.where(cancelled, "B", None),
        }))
    return pd.concat(rows, ignore_index=True)


def make_sfo(seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    regions = {"US": 2_500_000, "Asia": 450_000, "Europe": 280_000, "Canada": 120_000,
               "Mexico": 90_000, "Australia / Oceania": 60_000, "Middle East": 25_000}
    months = pd.date_range("2005-07-01", "2025-09-01", freq="MS")
    rows = []
    for reg, base in regions.items():
        growth = rng.uniform(0.01, 0.05)
        for i, m in enumerate(months):
            season = 1 + 0.18 * np.sin(2 * np.pi * (m.month - 4) / 12)
            level = base * (1 + growth) ** (i / 12) * season
            if pd.Timestamp("2020-03-01") <= m <= pd.Timestamp("2021-12-01"):
                level *= 0.15 + 0.5 * (m - pd.Timestamp("2020-03-01")).days / 640
            elif pd.Timestamp("2022-01-01") <= m <= pd.Timestamp("2023-06-01"):
                level *= 0.7 + 0.25 * (m - pd.Timestamp("2022-01-01")).days / 516
            level *= rng.normal(1, 0.03)
            for act, share in [("Enplaned", 0.49), ("Deplaned", 0.49), ("Thru / Transit", 0.02)]:
                rows.append({"Activity Period": int(m.strftime("%Y%m")),
                             "Operating Airline": "Synthetic Air", "GEO Summary":
                             "Domestic" if reg == "US" else "International",
                             "GEO Region": reg, "Activity Type Code": act,
                             "Price Category Code": "Other", "Terminal": "T1",
                             "Boarding Area": "A", "Passenger Count": int(level * share)})
    return pd.DataFrame(rows)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/synthetic")
    ap.add_argument("--per-day", type=int, default=400)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    make_flights(a.per_day).to_csv(out / "flights.csv", index=False)
    make_sfo().to_csv(out / "sfo_passengers.csv", index=False)
    print("wrote", out)
