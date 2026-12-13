"""Inspect the dataset. Fails loudly on broken data, reports unusual data."""
import numpy as np
import pandas as pd

from src.data.config import CITIES, POLLUTANTS, TARGET

REQUIRED = ["timestamp", "city", *POLLUTANTS, TARGET]


def validate(df):
    """Raise ValueError if the data cannot be trusted."""
    missing = [c for c in REQUIRED if c not in df.columns]
    if missing:
        raise ValueError(f"Missing columns: {missing}")
    if df.empty:
        raise ValueError("Dataset is empty")
    if df["timestamp"].isna().any():
        raise ValueError("Some timestamps are missing")
    unknown = sorted(set(df["city"]) - set(CITIES))
    if unknown:
        raise ValueError(f"Unknown cities: {unknown}")
    if df.duplicated(["city", "timestamp"]).any():
        raise ValueError("Duplicate (city, timestamp) rows")
    for col in [*POLLUTANTS, TARGET]:
        if not pd.api.types.is_numeric_dtype(df[col]):
            raise ValueError(f"{col} is not numeric")
        if (df[col] < 0).any() or np.isinf(df[col]).any():
            raise ValueError(f"{col} has negative or infinite values")
    if df[TARGET].isna().any():
        raise ValueError("Target has missing values")

    # The stored target must really be the same city's PM2.5 one hour later.
    later = df[["city", "timestamp", "pm2_5"]].copy()
    later["timestamp"] -= pd.Timedelta("1h")
    both = df.merge(later, on=["city", "timestamp"], suffixes=("", "_next")).dropna(subset=["pm2_5_next"])
    if ((both[TARGET] - both["pm2_5_next"]).abs() > 1e-6).any():
        raise ValueError("Target does not match the next hour's PM2.5")


def quality_report(df):
    """Markdown summary. Outliers are only counted: smog spikes can be real."""
    lines = ["# Data quality report", "",
             f"- Rows: {len(df)}",
             f"- Range: {df['timestamp'].min()} to {df['timestamp'].max()} (Asia/Karachi)",
             "- Duplicate city-hour rows: 0",
             "- Negative values: 0", "",
             "## Missing values", ""]
    lines += [f"- {c}: {int(df[c].isna().sum())}" for c in POLLUTANTS]
    lines += ["", "## Per city", "",
              "| city | rows | time gaps | mean PM2.5 | max PM2.5 | IQR outliers |",
              "|---|---|---|---|---|---|"]
    for city, g in df.groupby("city"):
        pm = g["pm2_5"]
        q1, q3 = pm.quantile([0.25, 0.75])
        gaps = int((g["timestamp"].sort_values().diff() > pd.Timedelta("1h")).sum())
        lines.append(f"| {city} | {len(g)} | {gaps} | {pm.mean():.1f} | {pm.max():.1f} "
                     f"| {int((pm > q3 + 1.5 * (q3 - q1)).sum())} |")
    return "\n".join(lines) + "\n"
