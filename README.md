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

Member 2 – Deep Learning Model Development & Training

1. Overview

Member 2 is responsible for developing and training the Long Short-Term Memory (LSTM) deep learning model for next-hour PM2.5 prediction.

The model is implemented using PyTorch and uses the prepared dataset provided by Member 1.

2. Model Architecture

An LSTM (Long Short-Term Memory) neural network is used to learn temporal patterns from the previous 24 hours of air quality and related features to predict the next-hour PM2.5 concentration.

Model specifications:

- Architecture: LSTM
- Framework: PyTorch
- Input shape: (batch_size, 24, 16)
- Sequence length: 24 hours
- Number of input features: 16
- Hidden size: 64
- Number of LSTM layers: 2
- Dropout: 0.2
- Output shape: (batch_size, 1)
- Output: Next-hour PM2.5 prediction

3. Training Configuration

The model is trained using the following configuration:

Parameter| Configuration
Optimizer| Adam
Learning rate| 0.001
Loss function| Mean Squared Error (MSE)
Framework| PyTorch
Input sequence| Previous 24 hours
Target| Next-hour PM2.5

The model is trained using the training dataset and evaluated on the validation dataset after each epoch.

The best-performing model checkpoint is saved based on validation performance.

4. Training and Validation

The training script ("src/train.py") performs the following operations:

1. Loads the prepared training and validation datasets.
2. Initializes the LSTM model.
3. Performs forward propagation.
4. Calculates prediction loss using MSE.
5. Updates model weights using the Adam optimizer.
6. Evaluates validation performance after each epoch.
7. Saves the best model checkpoint.

Early stopping is used to prevent unnecessary training when validation performance stops improving.

5. MLflow Experiment Tracking

MLflow is used to record the initial training experiment.

Experiment name: "air-quality-lstm"

Run name: "baseline-lstm"

The following artifacts are logged:

- Trained model checkpoint ("best.pt")
- Model configuration ("config.json")
- Scaler configuration ("scaler.json")
- Training parameters and performance metrics

6. Initial Training Results

The initial LSTM model achieved the following validation results:

Metric| Result
Validation MAE| 3.206
Validation RMSE| 5.468

These are validation results, not final test-set results. Final evaluation and comparison with the Project 2 baseline are performed separately.

7. Project Files

File| Description
"src/model.py"| LSTM model architecture
"src/train.py"| Model training and validation
"checkpoints/best.pt"| Best trained model checkpoint
"checkpoints/config.json"| Model configuration
"mlruns/"| Local MLflow experiment records

8. Running the Model

Run the following commands from the project root directory:

Test the model architecture:

python -m src.model

Train the model:

python -m src.train --run-name baseline-lstm

Open MLflow dashboard:

mlflow ui

Access the dashboard at:
http://127.0.0.1:5000

9. Deliverables

- PyTorch LSTM model implementation.
- Model training and validation script.
- Saved trained model checkpoint.
- MLflow experiment tracking.
- Model architecture and training documentation.

Member 2 provides the trained model and its interface to Member 3 for further experimentation and evaluation and to Member 4 for API integration.


See `docs/DATASET.md` for columns, decisions and handover notes.
