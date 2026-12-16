# Project 2 vs Project 3 (same test period)

| Model | MAE | MSE | RMSE | R2 |
|---|---|---|---|---|
| Persistence (last value) | 4.420 | 51.84 | 7.200 | - |
| Project 2 Linear Regression | 3.350 | 33.06 | 5.750 | 0.970 |
| **Project 3 LSTM** | 2.630 | 21.01 | 4.583 | 0.981 |

Evaluated model source: `e71d604da5594048baa255b50caba9af`

Config: `{'n_features': 16, 'seq_len': 24, 'hidden_size': 128, 'num_layers': 2, 'dropout': 0.2}`
