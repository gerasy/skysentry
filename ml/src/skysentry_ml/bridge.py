"""The Python side of the PyO3 boundary.

skysentry-core calls exactly two things here:

    scorer = load_scorer(model_dir)          # once, at service startup
    if_s, ae_s, flagged = scorer.score(values, rows, cols)   # per window

The contract is kept primitive on purpose - a flat list of floats in, a
3-tuple out - so it can be tested exactly from both languages and never
depends on pickling or shared ABI beyond CPython itself.

`load_scorer(":echo:")` returns a stdlib-only stub with the same contract:
the Rust boundary tests use it to verify marshalling without needing numpy,
torch or trained artifacts on sys.path.

Heavy imports happen inside `load_scorer` for the real path: module import
stays cheap and the echo path works in a bare interpreter.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

ECHO_MODEL_DIR = ":echo:"


class EchoScorer:
    """Deterministic stdlib-only scorer for boundary tests.

    Returns (mean, max, mean > 1.0) of the window values - trivially
    recomputable on the Rust side to assert exact equality.
    """

    def score(self, values: Sequence[float], rows: int, cols: int) -> tuple[float, float, bool]:
        if rows * cols != len(values):
            raise ValueError(f"shape mismatch: {rows}x{cols} != {len(values)}")
        mean = sum(values) / len(values) if values else 0.0
        peak = max(values) if values else 0.0
        return (mean, peak, mean > 1.0)


class Scorer:
    """Production scorer: features -> IsolationForest, standardized window ->
    LSTM autoencoder, calibrated thresholds -> OR-fused flag."""

    def __init__(self, model_dir: Path) -> None:
        import torch

        from skysentry_ml import calibration, detectors

        # One core: the scorer shares a box with the ingest path; latency
        # jitter from thread pools hurts more than single-thread throughput.
        torch.set_num_threads(1)
        self._iforest = detectors.load_iforest(model_dir)
        self._ae = detectors.load_autoencoder(model_dir)
        self._channel_stds = detectors.load_channel_stds(model_dir)
        self._thr_if, self._thr_ae = calibration.load_thresholds(
            model_dir / "calibration.json"
        )

    def score(self, values: Sequence[float], rows: int, cols: int) -> tuple[float, float, bool]:
        import numpy as np

        from skysentry_ml import detectors, features

        window = np.asarray(values, dtype=np.float32)
        if rows * cols != window.size:
            raise ValueError(f"shape mismatch: {rows}x{cols} != {window.size}")
        window = window.reshape(rows, cols)
        feats = features.extract_features(window)
        if_score = float(detectors.iforest_scores(self._iforest, feats[None])[0])
        standardized = features.standardize(window, self._channel_stds)
        ae_score = float(detectors.reconstruction_errors(self._ae, standardized[None])[0])
        flagged = if_score > self._thr_if or ae_score > self._thr_ae
        return (if_score, ae_score, flagged)


def load_scorer(model_dir: str) -> EchoScorer | Scorer:
    if model_dir == ECHO_MODEL_DIR:
        return EchoScorer()
    path = Path(model_dir)
    if not path.is_dir():
        raise FileNotFoundError(
            f"model dir {path} does not exist - run `make train` (or `make train-synth`) first"
        )
    return Scorer(path)
