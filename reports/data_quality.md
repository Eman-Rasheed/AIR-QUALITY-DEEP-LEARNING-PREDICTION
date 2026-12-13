# Data quality report

- Rows: 190339
- Range: 2022-08-05 00:00:00 to 2026-12-08 22:00:00 (Asia/Karachi)
- Duplicate city-hour rows: 0
- Negative values: 0

## Missing values

- pm2_5: 2
- pm10: 2
- carbon_monoxide: 2
- nitrogen_dioxide: 5
- sulphur_dioxide: 2
- ozone: 143

## Per city

| city | rows | time gaps | mean PM2.5 | max PM2.5 | IQR outliers |
|---|---|---|---|---|---|
| Islamabad | 38087 | 0 | 38.6 | 170.9 | 1339 |
| Karachi | 38087 | 0 | 30.2 | 448.9 | 2529 |
| Lahore | 38039 | 1 | 71.3 | 385.6 | 2350 |
| Rawalpindi | 38087 | 0 | 38.6 | 170.9 | 1339 |
| Sialkot | 38039 | 1 | 62.5 | 364.1 | 2138 |

## Splits

| split | samples | first input end | last input end |
|---|---|---|---|
| train | 130778 | 2022-08-05 23:00:00 | 2025-07-31 22:00:00 |
| val | 21300 | 2025-08-01 00:00:00 | 2026-01-25 11:00:00 |
| test | 38090 | 2026-01-25 13:00:00 | 2026-12-08 22:00:00 |

## Persistence baseline on test

- MAE: 4.420
- RMSE: 7.202
