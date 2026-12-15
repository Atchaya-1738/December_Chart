"""Cleaning + feature engineering shared by training and prediction.

Everything here is label-free, so the same function is applied to the labeled
development data, validation.csv and the December chart inputs.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

TARGET = "posted_rate"
EQUIPMENT = ["Dry Van", "Flatbed", "Reefer"]

FEATURES = [
    "distance", "log_distance", "weight", "weight_missing",
    "market_index", "mi_missing", "mi_day", "mi_prev", "mi_next", "mi_roll7", "mi_dev",
    "quote_signal", "qs_day",
    "equip", "dow", "dom", "is_holiday_week",
    "p_lat", "p_lon", "d_lat", "d_lon", "bearing", "hav_ratio",
]


def haversine(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(np.radians, [lat1, lon1, lat2, lon2])
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 3958.8 * 2 * np.arcsin(np.sqrt(a))


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Fix data-quality problems. Never drops rows (validation needs all 12,000)."""
    df = df.copy()
    df["date"] = pd.to_datetime(df["date"])
    # 1. ~0.6% of weights are negative: sign errors (magnitudes look like the rest) -> abs
    df["weight"] = df["weight"].abs()
    # 2. blank weight / market_index: keep NaN (trees handle it) + missing flags
    df["weight_missing"] = df["weight"].isna().astype(int)
    df["mi_missing"] = df["market_index"].isna().astype(int)
    return df


def build_date_table(frames: list[pd.DataFrame]) -> pd.DataFrame:
    """Daily market level from the *features* market_index / quote_signal.

    market_index = one daily market level + ~0.025 per-load noise, so the daily mean
    is a much cleaner signal. It uses no labels, so pooling train + validation +
    chart rows is leakage-free and gives every date (incl. each December day) a value.
    """
    allx = pd.concat([f[["date", "market_index", "quote_signal"]] for f in frames])
    t = allx.groupby("date").agg(mi_day=("market_index", "mean"), qs_day=("quote_signal", "mean"))
    t = t.reindex(pd.date_range(t.index.min(), t.index.max(), freq="D"))
    t = t.interpolate(limit_direction="both")
    t["mi_prev"] = t["mi_day"].shift(1).bfill()
    t["mi_next"] = t["mi_day"].shift(-1).ffill()
    t["mi_roll7"] = t["mi_day"].rolling(7, min_periods=1).mean()
    t.index.name = "date"
    return t.reset_index()


def make_features(df: pd.DataFrame, date_table: pd.DataFrame) -> pd.DataFrame:
    df = clean(df).merge(date_table, on="date", how="left")
    X = pd.DataFrame(index=df.index)
    X["distance"] = df["distance"]
    X["log_distance"] = np.log(df["distance"])
    X["weight"] = df["weight"]
    X["weight_missing"] = df["weight_missing"]
    # fill missing per-load market_index with that day's mean level
    X["market_index"] = df["market_index"].fillna(df["mi_day"])
    X["mi_missing"] = df["mi_missing"]
    for c in ["mi_day", "mi_prev", "mi_next", "mi_roll7", "qs_day"]:
        X[c] = df[c]
    X["mi_dev"] = X["market_index"] - X["mi_day"]
    X["quote_signal"] = df["quote_signal"]
    X["equip"] = pd.Categorical(df["equipment"], categories=EQUIPMENT)
    X["dow"] = df["date"].dt.dayofweek
    X["dom"] = df["date"].dt.day
    X["is_holiday_week"] = ((df["date"].dt.month == 12) & (df["date"].dt.day >= 22)).astype(int)
    X["p_lat"], X["p_lon"] = df["pickup_lat"], df["pickup_lon"]
    X["d_lat"], X["d_lon"] = df["delivery_lat"], df["delivery_lon"]
    X["bearing"] = np.degrees(np.arctan2(df["delivery_lon"] - df["pickup_lon"],
                                         df["delivery_lat"] - df["pickup_lat"]))
    X["hav_ratio"] = df["distance"] / haversine(df["pickup_lat"], df["pickup_lon"],
                                                df["delivery_lat"], df["delivery_lon"])
    return X[FEATURES]
