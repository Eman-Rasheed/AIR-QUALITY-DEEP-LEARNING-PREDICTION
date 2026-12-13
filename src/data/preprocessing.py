"""Turn raw readings into model features.

Training and the API both use these functions, so they can never disagree.
Only numpy and pandas are needed, which keeps deployment small.
"""
import json

import numpy as np
import pandas as pd

from src.data.config import (CITIES, FEATURES, MAX_FILL_HOURS, POLLUTANTS,
                             SCALER_PATH, SEQUENCE_LENGTH)


def add_segments(df):
    """Sort by city and time. A new segment starts at a new city or a time gap."""
    df = df.sort_values(["city", "timestamp"]).reset_index(drop=True)
    broken = (df["city"] != df["city"].shift()) | (df["timestamp"].diff() != pd.Timedelta("1h"))
    df["segment"] = broken.cumsum()
    return df


def forward_fill(df):
    """Fill short holes using PAST readings only (no peeking at the future)."""
    df = df.copy()
    df[POLLUTANTS] = df.groupby("segment")[POLLUTANTS].ffill(limit=MAX_FILL_HOURS)
    return df


def fit_scaler(train_rows):
    """Learn median, mean and standard deviation from TRAINING rows only."""
    values = train_rows[POLLUTANTS]
    median = values.median()
    filled = values.fillna(median)
    return {"median": median.to_dict(),
            "mean": filled.mean().to_dict(),
            "std": filled.std(ddof=0).replace(0, 1).to_dict()}


def save_scaler(scaler, path=SCALER_PATH):
    path.write_text(json.dumps(scaler, indent=2), encoding="utf-8")


def load_scaler(path=SCALER_PATH):
    return json.loads(path.read_text(encoding="utf-8"))


def build_features(df, scaler):
    """Return a float32 array (rows, features) in the order of FEATURES."""
    out = pd.DataFrame(index=df.index)
    for col in POLLUTANTS:
        filled = df[col].fillna(scaler["median"][col])
        out[col] = (filled - scaler["mean"][col]) / scaler["std"][col]
    time = df["timestamp"].dt
    # sin/cos so that 23:00 is close to 00:00 and December is close to January
    out["hour_sin"] = np.sin(2 * np.pi * time.hour / 24)
    out["hour_cos"] = np.cos(2 * np.pi * time.hour / 24)
    out["month_sin"] = np.sin(2 * np.pi * (time.month - 1) / 12)
    out["month_cos"] = np.cos(2 * np.pi * (time.month - 1) / 12)
    out["is_weekend"] = (time.day_of_week >= 5).astype(float)
    for city in CITIES:
        out[f"city_{city}"] = (df["city"] == city).astype(float)
    return out[FEATURES].to_numpy(dtype=np.float32)


def scale_target(y, scaler):
    return (np.asarray(y, dtype=np.float32) - scaler["mean"]["pm2_5"]) / scaler["std"]["pm2_5"]


def inverse_target(y_scaled, scaler):
    """Model output -> PM2.5 in µg/m³ (never below zero)."""
    y = np.asarray(y_scaled, dtype=np.float32) * scaler["std"]["pm2_5"] + scaler["mean"]["pm2_5"]
    return np.clip(y, 0, None)


def make_inference_window(history, city, scaler):
    """For the API: recent hourly readings -> array (1, 24, features).

    history: DataFrame with 'timestamp' and the six pollutant columns. It must
    hold at least the last 24 completed hours (no future forecast rows).
    Raises ValueError with a readable message if the input is not usable.
    """
    city = str(city).strip().title()
    if city not in CITIES:
        raise ValueError(f"City must be one of {CITIES}")
    missing = [c for c in ["timestamp", *POLLUTANTS] if c not in history.columns]
    if missing:
        raise ValueError(f"Missing columns: {missing}")

    df = history[["timestamp", *POLLUTANTS]].copy()
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df[POLLUTANTS] = df[POLLUTANTS].apply(pd.to_numeric, errors="coerce").astype(float)
    if df["timestamp"].isna().any() or df["timestamp"].duplicated().any():
        raise ValueError("Timestamps must be present and unique")
    if (df[POLLUTANTS] < 0).any().any() or np.isinf(df[POLLUTANTS]).any().any():
        raise ValueError("Pollutant values must be finite and not negative")

    df = df.sort_values("timestamp").tail(SEQUENCE_LENGTH).reset_index(drop=True)
    if len(df) < SEQUENCE_LENGTH:
        raise ValueError(f"Need {SEQUENCE_LENGTH} hourly readings, got {len(df)}")
    if (df["timestamp"].diff().dropna() != pd.Timedelta("1h")).any():
        raise ValueError("Readings must be consecutive hours")
    if df["pm2_5"].isna().sum() > MAX_FILL_HOURS:
        raise ValueError("Too many missing PM2.5 readings")

    df["city"] = city
    df["segment"] = 0
    return build_features(forward_fill(df), scaler)[None, :, :]
