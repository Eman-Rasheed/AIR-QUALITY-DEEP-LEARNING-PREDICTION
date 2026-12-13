# Dataset documentation

## Source
Copy of `data/processed/air_quality.csv` from the Project 2 repository
(github.com/kainat-Irshad/AIR-QUALITY-PM25-PREDICTION-2-, commit 548ef9c), gzipped.
Original provider: Open-Meteo Air Quality API (CAMS model estimates, not ground sensors).
Hourly, timezone Asia/Karachi, 2022-08-05 to 2026-12-08, 190,339 rows.

## Target
`target_pm2_5_next_1h`: the same city's PM2.5 (µg/m³) one hour after the last input hour.

## Features, in this exact order (16)
| # | feature | preparation |
|---|---|---|
| 1-6 | pm2_5, pm10, carbon_monoxide, nitrogen_dioxide, sulphur_dioxide, ozone | fill, then standardise |
| 7-8 | hour_sin, hour_cos | from timestamp |
| 9-10 | month_sin, month_cos | from timestamp |
| 11 | is_weekend | 0 or 1 |
| 12-16 | city_Islamabad, city_Karachi, city_Lahore, city_Rawalpindi, city_Sialkot | one-hot |

## Sequence format
`X`: float32 `(samples, 24, 16)`, oldest hour first. `y`: float32 `(samples, 1)`, scaled PM2.5.
`inverse_target(prediction, load_scaler())` converts back to µg/m³.

## Splits (chronological, never shuffled across time)
| split | last input hour | samples |
|---|---|---|
| train | before 2025-07-31 23:00 | 130,778 |
| validation | 2025-08-01 00:00 to 2026-01-25 11:00 | 21,300 |
| test | from 2026-01-25 13:00 (same rows as Project 2) | 38,090 |

## Decisions
- **24 hours:** covers one full daily cycle. It is a starting choice; Member 3 may test others.
- **Missing values:** filled from the previous reading (at most 3 hours, never across a gap),
  then with the training median. Nothing is filled from the future.
- **Scaling:** median, mean and standard deviation come from training-period rows only (`scaler.json`).
- **Outliers:** kept, because smog spikes can be real.
- **Dropped:** `pm2_5_outlier` (computed on the whole dataset, so it leaks), lat/lon (same
  information as the city), previous-hour columns (already inside the sequence).
- **Gaps:** Lahore and Sialkot each have one gap (December 2022 source glitch). No window crosses it.

## Limitations
- Values are model estimates on a coarse grid. Islamabad and Rawalpindi are very close: their
  PM2.5 summary statistics match and about 92% of all pollutant values are identical. Do not
  present them as two independent measurements.
- Windows overlap, so the samples are not independent.
- The test window has no complete smog season after January (it runs late January to early
  December 2026), while validation does include one.

## Baseline to beat (test set)
Persistence (next hour = this hour): MAE 4.420, RMSE 7.202.
Project 2 linear regression: MAE 3.348, RMSE 5.753, R² 0.970.
