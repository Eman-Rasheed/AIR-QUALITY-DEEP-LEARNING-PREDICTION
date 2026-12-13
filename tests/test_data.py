import numpy as np
import pandas as pd
import pytest

from src.data import config
from src.data.preprocessing import (add_segments, forward_fill, inverse_target,
                                    load_scaler, make_inference_window, scale_target)
from src.data.sequences import load_split, make_windows, window_ends
from src.data.validate import validate

SCALER = {k: {c: v for c in config.POLLUTANTS}
          for k, v in [("median", 10.0), ("mean", 10.0), ("std", 2.0)]}


def history(hours=24):
    df = pd.DataFrame({"timestamp": pd.date_range("2026-01-01", periods=hours, freq="h")})
    for col in config.POLLUTANTS:
        df[col] = 20.0
    return df


def test_windows_never_cross_a_gap_or_city():
    segments = [1] * 5 + [2] * 5
    assert window_ends(segments, 3).tolist() == [2, 3, 4, 7, 8, 9]
    features = np.arange(10).reshape(10, 1)
    assert make_windows(features, [4], 3).ravel().tolist() == [2, 3, 4]


def test_time_gap_starts_new_segment():
    df = history(4).drop(index=2).assign(city="Lahore")
    assert add_segments(df)["segment"].nunique() == 2


def test_fill_uses_past_only():
    df = history(3).assign(segment=1)
    df.loc[[0, 2], "pm2_5"] = np.nan
    out = forward_fill(df)["pm2_5"]
    assert np.isnan(out[0]) and out[2] == 20.0


def test_inference_shape():
    x = make_inference_window(history(30), " lahore ", SCALER)
    assert x.shape == (1, config.SEQUENCE_LENGTH, len(config.FEATURES))
    assert np.isfinite(x).all()


@pytest.mark.parametrize("change", [
    lambda d: d.head(23),                       # too short
    lambda d: d.drop(index=10),                 # hour missing
    lambda d: d.assign(pm10=-1.0),              # negative
    lambda d: d.assign(pm2_5=np.nan),           # no PM2.5
    lambda d: d.drop(columns="ozone"),          # column missing
])
def test_bad_input_is_rejected(change):
    with pytest.raises(ValueError):
        make_inference_window(change(history(24)), "Lahore", SCALER)


def test_unknown_city_is_rejected():
    with pytest.raises(ValueError):
        make_inference_window(history(), "Multan", SCALER)


def test_target_scaling_round_trip():
    assert np.allclose(inverse_target(scale_target([0, 55.5], SCALER), SCALER), [0, 55.5])


def test_validate_rejects_duplicates():
    df = history(2).assign(city="Lahore", **{config.TARGET: 20.0})
    with pytest.raises(ValueError):
        validate(pd.concat([df, df]))


def test_prepared_splits_are_chronological():
    splits = {n: load_split(n) for n in ("train", "val", "test")}
    for X, y, meta in splits.values():
        assert X.shape[1:] == (config.SEQUENCE_LENGTH, len(config.FEATURES))
        assert len(X) == len(y) == len(meta)
        assert np.isfinite(X).all() and np.isfinite(y).all()
    assert splits["train"][2]["target_time"].max() < splits["val"][2]["target_time"].min()
    assert splits["val"][2]["target_time"].max() < splits["test"][2]["target_time"].min()
    X, y, meta = splits["test"]
    assert np.allclose(inverse_target(y[:, 0], load_scaler()), meta["actual_pm2_5"], atol=1e-3)
