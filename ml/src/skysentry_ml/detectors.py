"""Two complementary detectors over telemetry windows.

- IsolationForest on hand-built features: strong on level/spread anomalies
  (vibration bursts, battery sag), cheap, and its verdicts trace back to
  named features. The baseline that must be beaten before anything fancier.
- LSTM autoencoder on standardized raw windows: learns the *temporal shape*
  of normal flight; reconstruction error rises on dynamics the features
  didn't anticipate. Small on purpose (runs on one CPU core next to the
  ingest path).

Both are trained on normal-flight windows only; thresholds come from
`calibration.py`, never from eyeballing scores.
"""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import torch
from numpy.typing import NDArray
from sklearn.ensemble import IsolationForest
from torch import Tensor, nn

from skysentry_ml.features import extract_features

F32 = NDArray[np.float32]
F64 = NDArray[np.float64]

SCALER_FILE = "scaler.json"
IFOREST_FILE = "iforest.joblib"
AE_FILE = "lstm_ae.pt"


# --------------------------------------------------------------------------
# IsolationForest baseline
# --------------------------------------------------------------------------

def features_matrix(windows: F32, t_start: F64, t_end: F64) -> F64:
    return np.stack(
        [extract_features(w, ts, te) for w, ts, te in zip(windows, t_start, t_end, strict=True)]
    )


def fit_iforest(features: F64, seed: int = 0) -> IsolationForest:
    model = IsolationForest(
        n_estimators=300,
        max_samples=min(256, features.shape[0]),
        random_state=seed,
        n_jobs=1,
    )
    model.fit(features)
    return model


def iforest_scores(model: IsolationForest, features: F64) -> F64:
    """Higher = more anomalous (sklearn's score_samples is inverted)."""
    return np.asarray(-model.score_samples(features), dtype=np.float64)


# --------------------------------------------------------------------------
# LSTM autoencoder
# --------------------------------------------------------------------------

@dataclasses.dataclass(frozen=True)
class AeConfig:
    channels: int
    hidden: int = 32
    latent: int = 16
    epochs: int = 100
    batch_size: int = 64
    lr: float = 1e-3
    patience: int = 12
    seed: int = 0


class LstmAutoencoder(nn.Module):
    """Seq2seq autoencoder: encode the window into one latent vector, then
    reconstruct the full sequence from it. The latent bottleneck (16 floats
    for 960 inputs) is what forces the model to learn structure instead of
    memorizing."""

    def __init__(self, channels: int, hidden: int, latent: int) -> None:
        super().__init__()
        self.encoder = nn.LSTM(channels, hidden, batch_first=True)
        self.to_latent = nn.Linear(hidden, latent)
        self.from_latent = nn.Linear(latent, hidden)
        self.decoder = nn.LSTM(hidden, hidden, batch_first=True)
        self.head = nn.Linear(hidden, channels)

    def forward(self, x: Tensor) -> Tensor:
        _, (h_n, _) = self.encoder(x)
        latent = self.to_latent(h_n[-1])
        seed = self.from_latent(latent).unsqueeze(1).expand(-1, x.shape[1], -1)
        decoded, _ = self.decoder(seed)
        return self.head(decoded)  # type: ignore[no-any-return]


def train_autoencoder(
    train: F32, val: F32, cfg: AeConfig
) -> tuple[LstmAutoencoder, list[tuple[float, float]]]:
    """Train on standardized normal windows with early stopping on val loss.

    Returns the best-val model and the (train, val) loss history. Determinism:
    seeded RNGs plus torch's deterministic algorithms; identical inputs give
    identical models on the same platform.
    """
    torch.manual_seed(cfg.seed)
    torch.use_deterministic_algorithms(True)
    model = LstmAutoencoder(cfg.channels, cfg.hidden, cfg.latent)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.lr)
    loss_fn = nn.MSELoss()
    x_train = torch.from_numpy(train)
    x_val = torch.from_numpy(val)
    generator = torch.Generator().manual_seed(cfg.seed)

    best_val = float("inf")
    best_state = {k: v.clone() for k, v in model.state_dict().items()}
    since_best = 0
    history: list[tuple[float, float]] = []
    for _epoch in range(cfg.epochs):
        model.train()
        perm = torch.randperm(x_train.shape[0], generator=generator)
        train_loss = 0.0
        for start in range(0, len(perm), cfg.batch_size):
            batch = x_train[perm[start : start + cfg.batch_size]]
            optimizer.zero_grad()
            loss = loss_fn(model(batch), batch)
            loss.backward()
            optimizer.step()
            train_loss += float(loss.detach()) * batch.shape[0]
        model.eval()
        with torch.no_grad():
            val_loss = float(loss_fn(model(x_val), x_val))
        history.append((train_loss / x_train.shape[0], val_loss))
        if val_loss < best_val - 1e-6:
            best_val = val_loss
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
            since_best = 0
        else:
            since_best += 1
            if since_best >= cfg.patience:
                break
    model.load_state_dict(best_state)
    model.eval()
    return model, history


def reconstruction_errors(model: LstmAutoencoder, windows: F32, batch_size: int = 256) -> F64:
    """Mean squared reconstruction error per window (higher = worse)."""
    out = np.empty(windows.shape[0], dtype=np.float64)
    with torch.no_grad():
        for start in range(0, windows.shape[0], batch_size):
            x = torch.from_numpy(windows[start : start + batch_size])
            err = ((model(x) - x) ** 2).mean(dim=(1, 2))
            out[start : start + x.shape[0]] = err.numpy()
    return out


# --------------------------------------------------------------------------
# Artifact I/O (one directory = one deployable model set)
# --------------------------------------------------------------------------

def save_artifacts(
    model_dir: Path,
    iforest: IsolationForest,
    ae: LstmAutoencoder,
    ae_cfg: AeConfig,
    channel_stds: F64,
) -> None:
    model_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(iforest, model_dir / IFOREST_FILE)
    torch.save(
        {"state_dict": ae.state_dict(), "config": dataclasses.asdict(ae_cfg)},
        model_dir / AE_FILE,
    )
    (model_dir / SCALER_FILE).write_text(
        json.dumps({"centering": "per_window_mean", "channel_stds": channel_stds.tolist()},
                   indent=2)
    )


def load_iforest(model_dir: Path) -> IsolationForest:
    model: IsolationForest = joblib.load(model_dir / IFOREST_FILE)
    return model


def load_autoencoder(model_dir: Path) -> LstmAutoencoder:
    payload: dict[str, Any] = torch.load(model_dir / AE_FILE, weights_only=True)
    cfg = payload["config"]
    model = LstmAutoencoder(cfg["channels"], cfg["hidden"], cfg["latent"])
    model.load_state_dict(payload["state_dict"])
    model.eval()
    return model


def load_channel_stds(model_dir: Path) -> F64:
    payload = json.loads((model_dir / SCALER_FILE).read_text())
    return np.asarray(payload["channel_stds"], dtype=np.float64)
