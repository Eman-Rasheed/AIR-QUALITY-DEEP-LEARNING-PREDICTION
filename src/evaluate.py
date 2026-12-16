import argparse
import shutil
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlflow
import numpy as np
from mlflow.tracking import MlflowClient

from src.data.preprocessing import inverse_target, load_scaler
from src.data.sequences import load_split
from src.model import load_checkpoint
from src.train import EXPERIMENT, predict

# Baselines from Project 2 / the data report (same test period).
BASELINES = {
    "Persistence (last value)": {"MAE": 4.42, "RMSE": 7.20, "R2": None},
    "Project 2 Linear Regression": {"MAE": 3.35, "RMSE": 5.75, "R2": 0.970},
}


def pick_run(run_id):
    if run_id:
        return run_id
    runs = mlflow.search_runs(
        experiment_names=[EXPERIMENT],
        filter_string="metrics.best_val_rmse > 0 and tags.mlflow.runName != 'smoke-test'",
        order_by=["metrics.best_val_rmse ASC"],
        max_results=1,
    )
    if runs.empty:
        raise SystemExit("No finished training runs found in MLflow.")
    return runs.iloc[0]["run_id"]


def fmt(v, digits=3):
    return "-" if v is None else f"{v:.{digits}f}"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run-id", default=None)
    p.add_argument("--checkpoint", default=None,
                   help="evaluate this checkpoint file directly (no MLflow history needed)")
    a = p.parse_args()

    mlflow.set_experiment(EXPERIMENT)
    Path("checkpoints").mkdir(exist_ok=True)
    if a.checkpoint:
        run_id = None
        ckpt_path = a.checkpoint
        print("Evaluating checkpoint:", ckpt_path)
    else:
        run_id = pick_run(a.run_id)
        print("Selected training run:", run_id)
        ckpt_path = mlflow.artifacts.download_artifacts(run_id=run_id, artifact_path="best.pt")
    source = run_id or str(ckpt_path)
    model, config = load_checkpoint(ckpt_path)
    if Path(ckpt_path).resolve() != Path("checkpoints/selected.pt").resolve():
        shutil.copy(ckpt_path, "checkpoints/selected.pt")

    X, y, _ = load_split("test")
    scaler = load_scaler()
    pred = np.asarray(inverse_target(predict(model, X, "cpu"), scaler)).ravel()
    true = np.asarray(inverse_target(y, scaler)).ravel()

    err = pred - true
    mae = float(np.abs(err).mean())
    mse = float((err ** 2).mean())
    rmse = float(np.sqrt(mse))
    r2 = float(1 - (err ** 2).sum() / ((true - true.mean()) ** 2).sum())
    print(f"TEST  MAE {mae:.3f}  MSE {mse:.3f}  RMSE {rmse:.3f}  R2 {r2:.4f}")

    # --- plots ---
    n = min(300, len(true))
    fig1, ax = plt.subplots(1, 2, figsize=(13, 4))
    ax[0].plot(true[:n], label="Actual")
    ax[0].plot(pred[:n], label="Predicted")
    ax[0].set(title=f"Actual vs predicted PM2.5 (first {n} test samples)",
              xlabel="Test sample (hourly)", ylabel="PM2.5 (ug/m3)")
    ax[0].legend()
    ax[1].scatter(true, pred, s=2, alpha=0.3)
    lim = [0, max(true.max(), pred.max())]
    ax[1].plot(lim, lim, "r--", label="Perfect prediction")
    ax[1].set(title="Predicted vs actual (all test samples)",
              xlabel="Actual PM2.5 (ug/m3)", ylabel="Predicted PM2.5 (ug/m3)")
    ax[1].legend()
    fig1.tight_layout()

    fig2 = None
    if run_id:   # loss curves come from MLflow, so they need a known training run
        client = MlflowClient()
        tr = client.get_metric_history(run_id, "train_loss")
        va = client.get_metric_history(run_id, "val_loss")
        fig2, ax2 = plt.subplots(figsize=(6, 4))
        ax2.plot([m.step for m in tr], [m.value for m in tr], label="Train loss")
        ax2.plot([m.step for m in va], [m.value for m in va], label="Validation loss")
        ax2.set(title="Training vs validation loss", xlabel="Epoch", ylabel="MSE (scaled)")
        ax2.legend()
        fig2.tight_layout()

    # --- comparison table ---
    rows = ["| Model | MAE | MSE | RMSE | R2 |", "|---|---|---|---|---|"]
    for name, b in BASELINES.items():
        rows.append(f"| {name} | {fmt(b['MAE'])} | {fmt(b['RMSE'] ** 2, 2)} | {fmt(b['RMSE'])} | {fmt(b['R2'], 3)} |")
    rows.append(f"| **Project 3 LSTM** | {mae:.3f} | {mse:.2f} | {rmse:.3f} | {r2:.3f} |")
    table = "\n".join(rows)
    print("\n" + table)

    Path("reports").mkdir(exist_ok=True)
    fig1.savefig("reports/actual_vs_predicted.png", dpi=150)
    if fig2 is not None:
        fig2.savefig("reports/loss_curves.png", dpi=150)
    Path("reports/project2_vs_project3.md").write_text(
        "# Project 2 vs Project 3 (same test period)\n\n" + table + "\n\n"
        f"Evaluated model source: `{source}`\n\nConfig: `{config}`\n")

    with mlflow.start_run(run_name="final-test-evaluation"):
        mlflow.set_tag("model_source", source)
        mlflow.log_params({f"model_{k}": v for k, v in config.items()})
        mlflow.log_metrics({"test_mae": mae, "test_mse": mse, "test_rmse": rmse, "test_r2": r2})
        mlflow.log_artifact("reports/actual_vs_predicted.png")
        if fig2 is not None:
            mlflow.log_artifact("reports/loss_curves.png")
        mlflow.log_artifact("reports/project2_vs_project3.md")
        mlflow.log_artifact("checkpoints/selected.pt")
    print("\nSaved plots and report to reports/, model to checkpoints/selected.pt")


if __name__ == "__main__":
    main()