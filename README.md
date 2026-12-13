# Air Quality Deep Learning Prediction

Next-hour PM2.5 prediction for Lahore, Islamabad, Rawalpindi, Sialkot and Karachi
with an LSTM (PyTorch) and MLflow.

## Data preparation (Member 1)

```
python -m venv .venv
.venv\Scripts\activate          # Windows   (Linux/Mac: source .venv/bin/activate)
pip install -r requirements.txt
python -m src.data.prepare
python -m pytest -q
```

Use the prepared data:

```python
from src.data.sequences import load_split

X_train, y_train, meta_train = load_split("train")   # X: (samples, 24, 16)
```

See `docs/DATASET.md` for columns, decisions and handover notes.
