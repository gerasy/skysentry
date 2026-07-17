"""The Python half of the PyO3 contract (the Rust half lives in
core/tests/pyo3_boundary.rs and calls the same EchoScorer)."""

import json
from pathlib import Path

import numpy as np
import pytest

from skysentry_ml import bridge, calibration, detectors, features


def test_echo_scorer_contract() -> None:
    scorer = bridge.load_scorer(":echo:")
    if_s, ae_s, flagged = scorer.score([1.0, 2.0, 3.0, 4.0], 2, 2)
    assert if_s == pytest.approx(2.5)
    assert ae_s == pytest.approx(4.0)
    assert flagged is True


def test_echo_scorer_rejects_shape_mismatch() -> None:
    scorer = bridge.load_scorer(":echo:")
    with pytest.raises(ValueError, match="shape mismatch"):
        scorer.score([1.0, 2.0, 3.0], 2, 2)


def test_missing_model_dir_raises_with_hint() -> None:
    with pytest.raises(FileNotFoundError, match="make train"):
        bridge.load_scorer("/nonexistent/models")


def test_real_scorer_roundtrip(tmp_path: Path) -> None:
    """Train a miniature model set, then score through the same entry point
    the Rust service uses."""
    rng = np.random.default_rng(0)
    rows = 64
    train = rng.normal(0, 0.1, size=(48, rows, features.NUM_CHANNELS)).astype(np.float32)
    ts = np.arange(48, dtype=np.float64) * 1.6
    te = ts + (rows - 1) / 10.0

    cfg = detectors.AeConfig(channels=features.NUM_CHANNELS, hidden=16, latent=8, epochs=2)
    ae, _ = detectors.train_autoencoder(train[:-8], train[-8:], cfg)
    iforest = detectors.fit_iforest(detectors.features_matrix(train, ts, te))
    detectors.save_artifacts(tmp_path, iforest, ae, cfg, features.fit_channel_stds(train))
    (tmp_path / "calibration.json").write_text(json.dumps({
        "iforest": {"threshold": 0.6}, "ae": {"threshold": 5.0},
    }))

    scorer = bridge.load_scorer(str(tmp_path))
    window = train[0].reshape(-1).tolist()
    if_s, ae_s, flagged = scorer.score(window, rows, features.NUM_CHANNELS)
    assert np.isfinite(if_s) and np.isfinite(ae_s)
    assert isinstance(flagged, bool)
    # A clean training window must not sit above a permissive threshold.
    assert not flagged

    with pytest.raises(ValueError, match="shape mismatch"):
        scorer.score(window[:-1], rows, features.NUM_CHANNELS)

    # Determinism across calls: the service relies on it for reproducible runs.
    assert scorer.score(window, rows, features.NUM_CHANNELS) == (if_s, ae_s, flagged)
    # And thresholds loaded from calibration.json actually gate the flag.
    thr_if, thr_ae = calibration.load_thresholds(tmp_path / "calibration.json")
    assert flagged == (if_s > thr_if or ae_s > thr_ae)
