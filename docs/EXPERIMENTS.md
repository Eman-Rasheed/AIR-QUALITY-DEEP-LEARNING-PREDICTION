Project 3: Experiment Tracking, Hyperparameter Tuning and Evaluation

1. Overview

This project uses a PyTorch LSTM model to predict next-hour PM2.5 concentrations for Lahore, Islamabad, Rawalpindi, Sialkot and Karachi.

MLflow was used to track experiments, parameters, metrics and model artifacts.

2. Experiment Setup

Nine controlled experiments were conducted to investigate the effect of different hyperparameters.

The parameters investigated included:

- Hidden size
- Number of LSTM layers
- Dropout
- Learning rate

Each experiment was trained for 15 epochs.

3. Experiment Results

Experiment| Best Validation MAE| Best Validation RMSE
Hidden size 128| 3.003| 5.218
Learning rate 0.002| 3.088| 5.305
Dropout 0.1| 3.155| 5.408
Baseline| 3.206| 5.468
1 LSTM layer| 3.150| 5.472
3 LSTM layers| 3.222| 5.525
Learning rate 0.0005| 3.392| 5.701
Hidden size 32| 3.408| 5.812
Dropout 0.3| 3.443| 5.859

The hidden size 128 experiment achieved the lowest validation MAE and RMSE and was selected.

4. Selected Model Configuration

- Hidden size: 128
- Number of layers: 2
- Dropout: 0.2
- Learning rate: 0.001
- Optimizer: Adam
- Loss function: Mean Squared Error (MSE)

5. Final Test Evaluation

The selected model was evaluated on the held-out test dataset.

Metric| Test Result
MAE| 2.630
MSE| 21.008
RMSE| 4.583
R²| 0.9807

6. Project 2 vs Project 3 Comparison

Metric| Persistence Baseline| Project 2 Linear Regression| Project 3 LSTM
MAE| 4.42| 3.35| 2.630
MSE| 51.84| 33.06| 21.008
RMSE| 7.20| 5.75| 4.583
R²| Not reported| 0.970| 0.9807

The LSTM achieved better results across all reported metrics compared with the Project 2 linear regression model.

Its MAE was approximately 21% lower.

7. Visualizations

Actual vs Predicted PM2.5

"Actual vs Predicted" (../reports/actual_vs_predicted.png)

Training and Validation Loss

"Loss Curves" (../reports/loss_curves.png)

8. MLflow Tracking

MLflow was used to record:

- Experiment parameters
- Training and validation losses
- Validation MAE and RMSE
- Model artifacts
- Trained model information

The experiment name was "air-quality-lstm".

Ten MLflow screenshots are available in:

"reports/mlflow_screenshots/"

9. Conclusion

The experiments demonstrate that the selected LSTM configuration achieved strong predictive performance on the held-out test dataset.

The Project 3 model outperformed both the persistence baseline and the Project 2 linear regression baseline on the reported test metrics.

Limitation: The experiments used a single random seed, so small differences between configurations should be interpreted cautiously.