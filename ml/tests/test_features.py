"""Feature extraction: exact values on crafted windows, schema consistency."""

import numpy as np
import pytest

from skysentry_ml import features
from skysentry_ml.gen.skysentry.v1 import telemetry_pb2 as pb

ROWS = 64
FS = 10.0


def make_window() -> np.ndarray:
    return np.zeros((ROWS, features.NUM_CHANNELS), dtype=np.float32)


def test_channel_indices_match_proto_enum() -> None:
    """The .proto is the source of truth; the plain-int mirror must agree."""
    proto = {name.removeprefix("CHANNEL_").lower(): value
             for name, value in pb.Channel.items()}
    assert len(proto) == features.NUM_CHANNELS
    for idx, name in enumerate(features.CHANNEL_NAMES):
        assert proto[name] == idx, f"{name}: proto={proto[name]} python={idx}"


def test_feature_names_match_vector_length() -> None:
    vec = features.extract_features(make_window())
    assert len(features.feature_names()) == len(vec)


def test_std_and_range_of_known_signal() -> None:
    w = make_window()
    t = np.arange(ROWS) / FS
    w[:, features.ROLL] = np.sin(2 * np.pi * 2.5 * t)  # amp 1, 2.5 Hz
    vec = features.extract_features(w, 0.0, (ROWS - 1) / FS)
    names = features.feature_names()
    by_name = dict(zip(names, vec, strict=True))
    assert by_name["roll_std"] == pytest.approx(1 / np.sqrt(2), rel=0.05)
    assert by_name["roll_range"] == pytest.approx(2.0, rel=0.05)


def test_band_energy_flags_in_band_oscillation_only() -> None:
    t = np.arange(ROWS) / FS
    w = make_window()
    w[:, features.ROLL_RATE] = np.sin(2 * np.pi * 2.5 * t)  # inside 1-4 Hz
    w[:, features.PITCH_RATE] = np.sin(2 * np.pi * 0.3 * t)  # below the band
    by_name = dict(zip(features.feature_names(),
                       features.extract_features(w, 0.0, (ROWS - 1) / FS), strict=True))
    assert by_name["roll_rate_band1to4hz"] > 0.9
    assert by_name["pitch_rate_band1to4hz"] < 0.3


def test_battery_slope_recovers_ramp() -> None:
    w = make_window()
    t = np.arange(ROWS) / FS
    w[:, features.BATT_V] = 16.0 - 0.25 * t  # sagging at 0.25 V/s
    by_name = dict(zip(features.feature_names(),
                       features.extract_features(w, 0.0, (ROWS - 1) / FS), strict=True))
    assert by_name["batt_v_slope"] == pytest.approx(-0.25, rel=1e-3)


def test_extract_features_rejects_bad_shapes() -> None:
    with pytest.raises(ValueError, match="expected"):
        features.extract_features(np.zeros((ROWS, 3), dtype=np.float32))


def test_standardize_centers_each_window() -> None:
    rng = np.random.default_rng(0)
    w = rng.normal(5.0, 2.0, size=(ROWS, features.NUM_CHANNELS)).astype(np.float32)
    stds = np.full(features.NUM_CHANNELS, 2.0)
    z = features.standardize(w, stds)
    assert np.allclose(z.mean(axis=0), 0.0, atol=1e-5)
    assert z.std() == pytest.approx(1.0, rel=0.1)


def test_fit_channel_stds_floors_constant_channels() -> None:
    windows = np.zeros((10, ROWS, features.NUM_CHANNELS), dtype=np.float32)
    stds = features.fit_channel_stds(windows)
    assert (stds >= 1e-6).all()
