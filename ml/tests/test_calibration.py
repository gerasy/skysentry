"""Threshold calibration: the quantile math, the small-sample fallback, and
the persistence-rule replay."""

from pathlib import Path

import numpy as np
import pytest

from skysentry_ml import calibration


def test_windows_per_hour_from_stride() -> None:
    t_end = np.arange(100, dtype=np.float64) * 1.6  # production stride at 10 Hz
    assert calibration.windows_per_hour(t_end) == pytest.approx(2250.0)


def test_quantile_threshold_hits_requested_alpha() -> None:
    rng = np.random.default_rng(0)
    scores = rng.uniform(0.0, 1.0, size=9999)
    rep = calibration.pick_threshold("t", scores, alpha=0.01, margin_frac=0.25)
    assert rep.method == "quantile"
    assert rep.threshold == pytest.approx(0.99, abs=0.01)
    assert rep.alpha_effective <= 0.01
    # Empirical exceedances agree with alpha within sampling noise.
    assert rep.val_exceedances == pytest.approx(0.01 * len(scores), abs=40)


def test_small_sample_falls_back_to_max_margin() -> None:
    scores = np.linspace(0.0, 1.0, 50)
    rep = calibration.pick_threshold("t", scores, alpha=1e-4, margin_frac=0.25)
    assert rep.method == "max_margin"
    assert rep.threshold > scores.max()
    assert rep.val_exceedances == 0
    assert rep.alpha_effective == pytest.approx(1 / 51)
    assert rep.fp_upper_95 == pytest.approx(3 / 50)


def test_threshold_needs_minimum_data() -> None:
    with pytest.raises(ValueError, match="not a calibration"):
        calibration.pick_threshold("t", np.array([1.0, 2.0]), 0.01, 0.25)


@pytest.mark.parametrize(
    ("flags", "k", "events"),
    [
        ([False] * 8, 2, 0),
        ([True, False] * 4, 2, 0),  # never two in a row
        ([True, True, False, True, True, True], 2, 2),
        ([True, True, True, True], 2, 1),  # one contiguous run = one event
        ([True, False, True], 1, 2),
    ],
)
def test_count_events_persistence_rule(flags: list[bool], k: int, events: int) -> None:
    assert calibration.count_events(np.array(flags), k) == events


def test_calibrate_end_to_end_and_report(tmp_path: Path) -> None:
    rng = np.random.default_rng(1)
    n = 3000
    if_scores = rng.normal(0.45, 0.05, n)
    ae_scores = rng.gamma(2.0, 0.25, n)
    t_end = np.arange(n, dtype=np.float64) * 1.6
    result = calibration.calibrate(
        if_scores, ae_scores, t_end, calibration.CalibrationConfig(budget_fa_per_hour=2.0)
    )
    assert result.iforest.method == "quantile"
    assert result.ae.method == "quantile"
    assert result.iforest.threshold > np.median(if_scores)
    report = calibration.format_report(result)
    assert "calibration report" in report
    assert "persistence" in report

    path = tmp_path / "calibration.json"
    calibration.save(result, path)
    thr_if, thr_ae = calibration.load_thresholds(path)
    assert thr_if == pytest.approx(result.iforest.threshold)
    assert thr_ae == pytest.approx(result.ae.threshold)


def test_report_flags_uncertifiable_budget() -> None:
    rng = np.random.default_rng(2)
    result = calibration.calibrate(
        rng.normal(size=60),
        rng.normal(size=60),
        np.arange(60, dtype=np.float64) * 1.6,
        calibration.CalibrationConfig(budget_fa_per_hour=1.0),
    )
    assert result.iforest.method == "max_margin"
    assert "NOTE" in calibration.format_report(result)
