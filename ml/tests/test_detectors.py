"""Detectors: sane anomaly ordering, training determinism, artifact I/O."""

from pathlib import Path

import numpy as np

from skysentry_ml import detectors, features

RNG = np.random.default_rng(0)
ROWS, C = 32, features.NUM_CHANNELS


def normal_windows(n: int, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    t = np.arange(ROWS) / 10.0
    windows = rng.normal(0.0, 0.1, size=(n, ROWS, C))
    windows += np.sin(2 * np.pi * 0.5 * t)[None, :, None]  # shared slow dynamic
    return windows.astype(np.float32)


def test_iforest_ranks_outliers_above_inliers() -> None:
    """Like the replay fault injectors, the anomaly perturbs a correlated
    set of channels: isolation forests dilute single-feature outliers across
    many irrelevant dimensions, and pretending otherwise here would just
    encode a fragile expectation."""
    w = normal_windows(200)
    ts = np.arange(200, dtype=np.float64) * 1.6
    te = ts + (ROWS - 1) / 10.0
    feats = detectors.features_matrix(w, ts, te)
    model = detectors.fit_iforest(feats)

    storm = w[:5].copy()
    storm[:, 8:24, :] += RNG.normal(0.0, 1.5, size=(5, 16, C)).astype(np.float32)
    feats_storm = detectors.features_matrix(storm, ts[:5], te[:5])
    inlier = detectors.iforest_scores(model, feats)
    outlier = detectors.iforest_scores(model, feats_storm)
    assert outlier.min() > np.percentile(inlier, 99)


def make_cfg(**kw: object) -> detectors.AeConfig:
    defaults: dict[str, object] = {"channels": C, "hidden": 16, "latent": 8,
                                   "epochs": 5, "batch_size": 32, "seed": 0}
    defaults.update(kw)
    return detectors.AeConfig(**defaults)  # type: ignore[arg-type]


def test_autoencoder_learns_and_is_deterministic() -> None:
    train, val = normal_windows(96), normal_windows(24, seed=1)
    _, hist_a = detectors.train_autoencoder(train, val, make_cfg())
    _, hist_b = detectors.train_autoencoder(train, val, make_cfg())
    assert hist_a[-1][1] < hist_a[0][1], "val loss must decrease"
    assert hist_a == hist_b, "same seed must reproduce identical training"


def test_autoencoder_scores_shape_anomalies_higher() -> None:
    train, val = normal_windows(96), normal_windows(24, seed=1)
    model, _ = detectors.train_autoencoder(train, val, make_cfg(epochs=30))
    clean = detectors.reconstruction_errors(model, normal_windows(16, seed=2))
    broken = normal_windows(16, seed=2)
    broken[:, :, features.ROLL] = RNG.normal(0, 3.0, size=(16, ROWS))  # decorrelated
    dirty = detectors.reconstruction_errors(model, broken)
    assert np.median(dirty) > 3 * np.median(clean)


def test_artifact_roundtrip(tmp_path: Path) -> None:
    train, val = normal_windows(64), normal_windows(16, seed=1)
    cfg = make_cfg(epochs=2)
    ae, _ = detectors.train_autoencoder(train, val, cfg)
    ts = np.arange(64, dtype=np.float64) * 1.6
    feats = detectors.features_matrix(train, ts, ts + 3.1)
    iforest = detectors.fit_iforest(feats)
    stds = features.fit_channel_stds(train)

    detectors.save_artifacts(tmp_path, iforest, ae, cfg, stds)
    ae2 = detectors.load_autoencoder(tmp_path)
    if2 = detectors.load_iforest(tmp_path)
    stds2 = detectors.load_channel_stds(tmp_path)

    np.testing.assert_allclose(stds, stds2)
    np.testing.assert_allclose(
        detectors.reconstruction_errors(ae, val), detectors.reconstruction_errors(ae2, val)
    )
    np.testing.assert_allclose(
        detectors.iforest_scores(iforest, feats), detectors.iforest_scores(if2, feats)
    )
