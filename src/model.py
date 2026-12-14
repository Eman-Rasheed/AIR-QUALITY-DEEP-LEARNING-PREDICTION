import torch
import torch.nn as nn

from src.data.config import FEATURES, SEQUENCE_LENGTH


class PM25LSTM(nn.Module):
    def __init__(self, n_features=len(FEATURES), hidden_size=64, num_layers=2, dropout=0.2):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=n_features,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,                          # (batch, time, features)
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(hidden_size, 1))

    def forward(self, x):
        out, _ = self.lstm(x)          # (batch, 24, hidden)
        return self.head(out[:, -1])   # last time step -> (batch, 1)


def build_model(config):
    """Create the model from a plain dict, so checkpoints can rebuild it."""
    return PM25LSTM(
        n_features=config.get("n_features", len(FEATURES)),
        hidden_size=config["hidden_size"],
        num_layers=config["num_layers"],
        dropout=config["dropout"],
    )


def load_checkpoint(path, device="cpu"):
    """Used by Members 3 and 4: returns (model in eval mode, config)."""
    ckpt = torch.load(path, map_location=device)
    model = build_model(ckpt["config"])
    model.load_state_dict(ckpt["state_dict"])
    model.to(device).eval()
    return model, ckpt["config"]


if __name__ == "__main__":
    m = PM25LSTM()
    print(m(torch.randn(4, SEQUENCE_LENGTH, len(FEATURES))).shape)   # expect (4, 1)