"""Member 1 pipeline:  python -m src.data.prepare

raw data -> checks -> chronological split -> scaling -> sequence index
"""
import numpy as np
import pandas as pd

from src.data import config
from src.data.preprocessing import (add_segments, build_features, fit_scaler,
                                    forward_fill, save_scaler, scale_target)
from src.data.sequences import window_ends
from src.data.validate import quality_report, validate


def split_ends(df, ends):
    """Assign each window to train / val / test by the time of its last hour.

    The extra 1 hour gap stops a training target from falling inside validation,
    and a validation target from falling inside test.
    """
    hour = pd.Timedelta("1h")
    val_start = pd.Timestamp(config.VAL_START)
    test_start = pd.Timestamp(config.TEST_START)
    time = df["timestamp"].iloc[ends].to_numpy()
    return {"train": ends[time < val_start - hour],
            "val": ends[(time >= val_start) & (time < test_start - hour)],
            "test": ends[time >= test_start]}


def main():
    raw = pd.read_csv(config.RAW_PATH, parse_dates=["timestamp"])
    validate(raw)

    # Keep only what we need. pm2_5_outlier is dropped on purpose: Project 2
    # computed it from the whole dataset, so it would leak test information.
    df = add_segments(raw[["timestamp", "city", *config.POLLUTANTS, config.TARGET]])
    report = quality_report(df)

    config.PROCESSED.mkdir(parents=True, exist_ok=True)
    config.REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.drop(columns="segment").to_csv(config.CLEAN_PATH, index=False,
                                      compression={"method": "gzip", "mtime": 0})

    filled = forward_fill(df)
    scaler = fit_scaler(filled[filled["timestamp"] < pd.Timestamp(config.VAL_START)])
    save_scaler(scaler)

    splits = split_ends(filled, window_ends(filled["segment"]))
    np.savez_compressed(
        config.ARRAYS_PATH,
        features=build_features(filled, scaler),
        y_scaled=scale_target(filled[config.TARGET], scaler),
        y_raw=filled[config.TARGET].to_numpy(dtype=np.float32),
        city_code=filled["city"].map(config.CITIES.index).to_numpy(dtype=np.int8),
        time_s=filled["timestamp"].to_numpy().astype("datetime64[s]").astype(np.int64),
        **{f"{name}_ends": ends for name, ends in splits.items()},
    )

    report += "\n## Splits\n\n| split | samples | first input end | last input end |\n|---|---|---|---|\n"
    for name, ends in splits.items():
        time = filled["timestamp"].iloc[ends]
        report += f"| {name} | {len(ends)} | {time.min()} | {time.max()} |\n"

    # Baseline "next hour = this hour": the minimum any model should beat.
    test = splits["test"]
    error = filled[config.TARGET].iloc[test].to_numpy() - filled["pm2_5"].iloc[test].to_numpy()
    report += (f"\n## Persistence baseline on test\n\n- MAE: {np.abs(error).mean():.3f}\n"
               f"- RMSE: {np.sqrt((error ** 2).mean()):.3f}\n")
    config.REPORT_PATH.write_text(report, encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
