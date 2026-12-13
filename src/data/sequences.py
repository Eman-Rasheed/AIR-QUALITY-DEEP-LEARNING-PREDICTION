"""24-hour windows for the LSTM, built on demand from data/processed/arrays.npz."""
import numpy as np
import pandas as pd

from src.data.config import ARRAYS_PATH, CITIES, SEQUENCE_LENGTH


def window_ends(segments, length=SEQUENCE_LENGTH):
    """Row numbers that have `length` consecutive hours (same city) ending there."""
    segments = np.asarray(segments)
    ends = np.arange(length - 1, len(segments))
    return ends[segments[ends] == segments[ends - length + 1]]


def make_windows(features, ends, length=SEQUENCE_LENGTH):
    """Return (samples, length, features); oldest hour first."""
    rows = np.asarray(ends)[:, None] + np.arange(-length + 1, 1)
    return features[rows]


def load_split(name, path=ARRAYS_PATH):
    """name = 'train', 'val' or 'test'.

    Returns X (samples, 24, features), y (samples, 1) scaled, and meta with the
    city, the predicted hour and the actual PM2.5 in µg/m³ (same order as X).
    """
    if name not in ("train", "val", "test"):
        raise ValueError("name must be 'train', 'val' or 'test'")
    if not path.exists():
        raise FileNotFoundError("Run first: python -m src.data.prepare")
    with np.load(path) as data:
        ends = data[f"{name}_ends"]
        X = make_windows(data["features"], ends)
        y = data["y_scaled"][ends][:, None]
        meta = pd.DataFrame({
            "city": np.array(CITIES)[data["city_code"][ends]],
            "target_time": pd.to_datetime(data["time_s"][ends], unit="s") + pd.Timedelta("1h"),
            "actual_pm2_5": data["y_raw"][ends],
        })
    return X, y, meta
