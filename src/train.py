import argparse
import json
import random
from pathlib import Path

import mlflow
import mlflow.pytorch
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from src.data.preprocessing import inverse_target, load_scaler
from src.data.sequences import load_split
from src.model import build_model

CHECKPOINT_DIR = Path("checkpoints")
EXPERIMENT = "air-quality-lstm"      # agree this name with Member 3


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def make_loader(X, y, batch_size, shuffle):
    ds = TensorDataset(torch.from_numpy(X), torch.from_numpy(y))
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle)


@torch.no_grad()
def predict(model, X, device, batch_size=1024):
    model.eval()
    out = []
    for i in range(0, len(X), batch_size):
        xb = torch.from_numpy(X[i:i + batch_size]).to(device)
        out.append(model(xb).cpu().numpy())
    return np.concatenate(out)


def metrics_ugm3(model, X, y_scaled, scaler, device):
    """MAE and RMSE in real units (ug/m3)."""
    pred = np.asarray(inverse_target(predict(model, X, device), scaler)).ravel()
    true = np.asarray(inverse_target(y_scaled, scaler)).ravel()
    err = pred - true
    return {"mae": float(np.abs(err).mean()), "rmse": float(np.sqrt((err ** 2).mean()))}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--hidden-size", type=int, default=64)
    p.add_argument("--num-layers", type=int, default=2)
    p.add_argument("--dropout", type=float, default=0.2)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--patience", type=int, default=5)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--run-name", default=None)
    a = p.parse_args()

    set_seed(a.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    X_tr, y_tr, _ = load_split("train")
    X_va, y_va, _ = load_split("val")
    scaler = load_scaler()
    train_loader = make_loader(X_tr, y_tr, a.batch_size, shuffle=True)   # shuffling windows is fine
    val_loader = make_loader(X_va, y_va, 1024, shuffle=False)

    config = {"n_features": X_tr.shape[2], "seq_len": X_tr.shape[1],
              "hidden_size": a.hidden_size, "num_layers": a.num_layers, "dropout": a.dropout}
    model = build_model(config).to(device)
    loss_fn = nn.MSELoss()
    opt = torch.optim.Adam(model.parameters(), lr=a.lr)

    CHECKPOINT_DIR.mkdir(exist_ok=True)
    best_path = CHECKPOINT_DIR / "best.pt"
    mlflow.set_experiment(EXPERIMENT)

    with mlflow.start_run(run_name=a.run_name):
        mlflow.log_params({**config, "lr": a.lr, "batch_size": a.batch_size, "epochs": a.epochs,
                           "patience": a.patience, "seed": a.seed, "optimizer": "Adam",
                           "loss": "MSE", "device": device,
                           "n_train": len(X_tr), "n_val": len(X_va)})

        best_val, bad_epochs = float("inf"), 0
        for epoch in range(1, a.epochs + 1):
            model.train()
            total = 0.0
            for xb, yb in train_loader:
                xb, yb = xb.to(device), yb.to(device)
                opt.zero_grad()
                loss = loss_fn(model(xb), yb)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                total += loss.item() * len(xb)
            train_loss = total / len(X_tr)

            model.eval()
            with torch.no_grad():
                val_loss = sum(loss_fn(model(xb.to(device)), yb.to(device)).item() * len(xb)
                               for xb, yb in val_loader) / len(X_va)
            val_m = metrics_ugm3(model, X_va, y_va, scaler, device)

            mlflow.log_metrics({"train_loss": train_loss, "val_loss": val_loss,
                                "val_mae": val_m["mae"], "val_rmse": val_m["rmse"]}, step=epoch)
            print(f"epoch {epoch:02d}  train {train_loss:.4f}  val {val_loss:.4f}  "
                  f"val MAE {val_m['mae']:.3f}  RMSE {val_m['rmse']:.3f}")

            if val_loss < best_val - 1e-5:
                best_val, bad_epochs = val_loss, 0
                torch.save({"state_dict": model.state_dict(), "config": config}, best_path)
            else:
                bad_epochs += 1
                if bad_epochs >= a.patience:
                    print(f"early stop at epoch {epoch}")
                    break

        # Reload the best epoch and record its final numbers
        ckpt = torch.load(best_path, map_location=device)
        model.load_state_dict(ckpt["state_dict"])
        final = metrics_ugm3(model, X_va, y_va, scaler, device)
        mlflow.log_metrics({"best_val_loss": best_val, "best_val_mae": final["mae"],
                            "best_val_rmse": final["rmse"]})
        (CHECKPOINT_DIR / "config.json").write_text(json.dumps(config, indent=2))
        mlflow.log_artifact(str(best_path))
        mlflow.log_artifact(str(CHECKPOINT_DIR / "config.json"))
        mlflow.log_artifact("data/processed/scaler.json")
        model.cpu().eval()
        try:
            # Newer MLflow: "pickle" avoids the pt2 format, which needs an input_example
            mlflow.pytorch.log_model(model, name="model", serialization_format="pickle")
        except TypeError:
            mlflow.pytorch.log_model(model, artifact_path="model")  # older MLflow
        print(f"best val MAE {final['mae']:.3f}  RMSE {final['rmse']:.3f}  -> {best_path}")


if __name__ == "__main__":
    main()