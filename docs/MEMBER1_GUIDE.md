# Member 1 guide: understand it, run it, explain it

## The flow
`raw CSV -> validate -> split into segments -> fill -> fit scaler (train) -> features -> window index`

## File by file
| file | job |
|---|---|
| `src/data/config.py` | every setting: features, window length, split dates |
| `src/data/validate.py` | stops on broken data; writes the quality summary |
| `src/data/preprocessing.py` | filling, scaling, features; also the API's input function |
| `src/data/sequences.py` | makes the 24-hour windows |
| `src/data/prepare.py` | runs everything in order |
| `tests/test_data.py` | proves the rules below |

## The ideas, with examples

**1. Sliding window.** With 3 hours instead of 24, PM2.5 = 10, 12, 15, 20, 18 gives:
`[10,12,15] -> 20` and `[12,15,20] -> 18`.

**2. LSTM input is 3D:** `(samples, time steps, features)` = `(130778, 24, 16)`.

**3. Segments.** If 3 o'clock is missing, `[1, 2, 4]` is not three consecutive hours.
Each city and each gap starts a new segment, and a window must stay inside one.

**4. Leakage** means training uses information it would not have in real life. We avoid it by:
splitting by time, fitting the scaler on training rows only, filling only from the past,
leaving a 1-hour gap at split borders, and dropping `pm2_5_outlier`.

**5. Why may a validation window look back into training hours?** Those hours are already
in the past when we predict. Leakage is about seeing the future or fitting on evaluation data.

**6. Standardising.** `z = (x - mean) / std`. With mean 50 and std 25, x = 100 gives z = 2,
and back: 2 × 25 + 50 = 100.

**7. Cyclical time.** As plain numbers, hours 23 and 0 look far apart. `sin` and `cos` put
them next to each other on a circle.

## Exam and viva traps
- *Is shuffling allowed?* Shuffling training **windows** between batches is fine. Shuffling
  **before the split** is leakage. Keep validation and test unshuffled.
- *Why not `fit_transform` on the test set?* It would use test statistics.
- *Why keep outliers?* Real pollution episodes are what we most want to predict.
- *Why not backfill missing values?* Backfill copies a future value into the past.
- *Is R² of 0.97 proof of a great model?* No. Persistence already gives 0.95, because one hour
  changes little. Compare against the baseline.
- *Are these sensor readings?* No, CAMS model estimates from Open-Meteo.
- *Will the LSTM beat linear regression?* Not guaranteed. Report honestly either way.

## Handover

**Member 2**
```python
import torch
from torch.utils.data import DataLoader, TensorDataset
from src.data.sequences import load_split

X, y, _ = load_split("train")
loader = DataLoader(TensorDataset(torch.from_numpy(X), torch.from_numpy(y)),
                    batch_size=256, shuffle=True)
# model: input_size=16, output shape (batch, 1)
```

**Member 3:** `load_split("test")` also returns `meta` (city, predicted hour, actual value).
Predictions go through `inverse_target` before computing MAE, MSE, RMSE and R². The test
rows match Project 2, so the numbers compare directly.

**Member 4:** call `make_inference_window(history, city, load_scaler())` from
`src.data.preprocessing`. `history` has `timestamp` plus the six pollutants for at least the
last 24 completed hours. From Open-Meteo, ask for more than 24 past hours and remove future
(forecast) rows first. Turn `ValueError` into an HTTP 422 or 503.
Plan deployment early: Vercel limits Python functions to 500 MB uncompressed on the standard
path, and a default Linux PyTorch install (with GPU libraries) is much larger. Use the CPU-only
build and check its size, export to ONNX, or pick another host.

## Git steps (after the empty repository exists)
The first push sets up `main`; your work goes through a Pull Request.
```
git init -b main
git add README.md .gitignore
git commit -m "Initial project setup"
git remote add origin https://github.com/YOUR-USERNAME/AIR-QUALITY-DEEP-LEARNING-PREDICTION.git
git push -u origin main
git checkout -b feature/eman-data-engineering
git add .
git commit -m "Add data preparation, sequences, tests and documentation"
git push -u origin feature/eman-data-engineering
```
Then open a Pull Request on GitHub from that branch into `main`.
