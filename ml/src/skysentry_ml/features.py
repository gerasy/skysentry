"""Channel layout and windowed feature extraction.

A window is a `(rows, cols)` float32 array: `rows` fused frames at ~10 Hz,
`cols` = the 15 channels defined by `Channel` in telemetry.proto. The channel
indices below are duplicated as plain ints for readability and asserted
against the generated protobuf enum in tests, so the .proto stays the single
source of truth.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

F32 = NDArray[np.float32]
F64 = NDArray[np.float64]

# Channel indices (see proto/skysentry/v1/telemetry.proto).
ROLL, PITCH, ROLL_RATE, PITCH_RATE, YAW_RATE = 0, 1, 2, 3, 4
VX, VY, VZ, BATT_V, BATT_A = 5, 6, 7, 8, 9
VIB_X, VIB_Y, VIB_Z, MOTOR_MEAN, MOTOR_SPREAD = 10, 11, 12, 13, 14
NUM_CHANNELS = 15

CHANNEL_NAMES = [
    "roll", "pitch", "roll_rate", "pitch_rate", "yaw_rate",
    "vx", "vy", "vz", "batt_v", "batt_a",
    "vib_x", "vib_y", "vib_z", "motor_mean", "motor_spread",
]

# Oscillation watch: control instability shows up as narrow-band energy here.
_BAND_CHANNELS = [ROLL_RATE, PITCH_RATE]
_BAND_HZ = (1.0, 4.0)


def window_rate_hz(rows: int, t_start: float, t_end: float) -> float:
    """Frame rate implied by the window's own timestamps (no config trusted)."""
    if t_end > t_start and rows > 1:
        return (rows - 1) / (t_end - t_start)
    return 10.0


def _band_energy_fraction(x: F64, fs: float, lo: float, hi: float) -> float:
    """Fraction of (non-DC) spectral energy inside [lo, hi] Hz."""
    x = x - x.mean()
    power = np.abs(np.fft.rfft(x)) ** 2
    freqs = np.fft.rfftfreq(len(x), 1.0 / fs)
    total = float(power[1:].sum())
    if total <= 0.0:
        return 0.0
    band = float(power[(freqs >= lo) & (freqs <= hi)].sum())
    return band / total


def feature_names() -> list[str]:
    """Names for `extract_features` output, in order (tested to match)."""
    names = [f"{ch}_std" for ch in CHANNEL_NAMES]
    names += [f"{ch}_range" for ch in CHANNEL_NAMES]
    names += ["batt_v_slope"]
    names += [f"{CHANNEL_NAMES[c]}_band{_BAND_HZ[0]:g}to{_BAND_HZ[1]:g}hz" for c in _BAND_CHANNELS]
    return names


def extract_features(window: F32, t_start: float = 0.0, t_end: float = 0.0) -> F64:
    """One window -> one feature vector for the IsolationForest.

    Everything here is deliberately explainable AND level-free: per-channel
    spreads and ranges, the battery-voltage slope (sag ramps), and 1-4 Hz
    band energy in the body rates (control oscillation).

    Level-free matters for cross-flight transfer: absolute means (battery
    current, motor output, vibration level) drift with battery discharge and
    flying style between flights of the same airframe, and turned every
    late-flight window into a false alarm. Within-window level *changes* are
    still visible to the detectors via ranges and the voltage slope.
    """
    if window.ndim != 2 or window.shape[1] != NUM_CHANNELS:
        raise ValueError(f"expected (rows, {NUM_CHANNELS}) window, got {window.shape}")
    w = np.nan_to_num(window.astype(np.float64), copy=False)
    rows = w.shape[0]
    fs = window_rate_hz(rows, t_start, t_end)

    parts: list[F64] = [
        w.std(axis=0),
        w.max(axis=0) - w.min(axis=0),
    ]
    t = np.arange(rows, dtype=np.float64) / fs
    slope = np.polynomial.polynomial.polyfit(t, w[:, BATT_V], 1)[1]
    parts.append(np.array([slope]))
    parts.append(
        np.array([_band_energy_fraction(w[:, c], fs, *_BAND_HZ) for c in _BAND_CHANNELS])
    )
    return np.concatenate(parts)


def fit_channel_stds(windows: F32) -> F64:
    """Per-channel std of *per-window-centered* training data.

    Centering first matters: absolute battery voltage drifts over a flight
    and absolute attitude depends on the maneuver, but their within-window
    residuals are stationary. A floor avoids dividing by ~0 for channels
    that are nearly constant in the training data.
    """
    if windows.ndim != 3:
        raise ValueError("expected (n, rows, cols)")
    centered = windows - windows.mean(axis=1, keepdims=True)
    stds = centered.astype(np.float64).std(axis=(0, 1))
    return np.maximum(stds, 1e-6)


def standardize(window: F32, channel_stds: F64) -> F32:
    """Per-window mean-centering + global per-channel scaling (AE input)."""
    centered = window.astype(np.float64) - window.mean(axis=0, keepdims=True)
    return (centered / channel_stds).astype(np.float32)
