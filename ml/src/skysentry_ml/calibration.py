"""Operating-point selection for the detectors.

A detector without a defensible threshold is a demo, not a monitor. The
procedure here is intentionally boring and fully stated:

1. The operator states a false-alarm budget in alarms per flight-hour
   (default 2/h - roughly "an operator will still look at these").
2. The budget converts to a per-window exceedance probability via the
   measured window rate: `alpha_total = budget / windows_per_hour`. Flags
   are OR-fused across the two detectors, so each detector gets a
   Bonferroni share `alpha = alpha_total / 2`. Conservative, but with two
   detectors the looseness is negligible and the math stays inspectable.
3. Each threshold is a conservative empirical quantile of the detector's
   scores on *clean validation windows*: the k-th order statistic with
   k = ceil((n+1)(1-alpha)), whose expected exceedance probability is
   (n+1-k)/(n+1) <= alpha. No distributional assumptions - flight-score
   tails are not Gaussian and we do not pretend otherwise.
4. Finite-sample honesty: with n validation windows, no threshold can
   certify alpha < 1/(n+1). If the requested budget needs more data than we
   have, we fall back to `max + 0.25 * (max - median)` and *say so*,
   reporting the achievable bound and the rule-of-three 95% upper
   confidence bound (3/n) instead of a made-up point estimate.
5. The service opens an event only after `k` consecutive flagged windows.
   Overlapping windows are strongly correlated, so no independence
   arithmetic is applied; instead the event rule is replayed over the
   validation stream and the observed event count is reported (target: 0).
"""

from __future__ import annotations

import dataclasses
import json
import math
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

F64 = NDArray[np.float64]


@dataclasses.dataclass(frozen=True)
class CalibrationConfig:
    budget_fa_per_hour: float = 2.0
    n_detectors: int = 2
    persistence_open: int = 2
    margin_frac: float = 0.25


@dataclasses.dataclass(frozen=True)
class ThresholdReport:
    detector: str
    threshold: float
    method: str  # "quantile" | "max_margin"
    alpha_requested: float
    alpha_effective: float  # expected exceedance bound of the chosen statistic
    fp_upper_95: float  # rule-of-three upper bound when 0 exceedances observed
    n_val: int
    val_exceedances: int


@dataclasses.dataclass(frozen=True)
class CalibrationResult:
    iforest: ThresholdReport
    ae: ThresholdReport
    windows_per_hour: float
    alpha_total: float
    persistence_open: int
    val_events: int
    n_val_needed: int  # windows required to certify the requested alpha


def windows_per_hour(t_end_sorted: F64) -> float:
    """Window rate implied by validation timestamps (median stride)."""
    if len(t_end_sorted) < 2:
        raise ValueError("need at least 2 validation windows to infer the rate")
    dt = float(np.median(np.diff(t_end_sorted)))
    if dt <= 0:
        raise ValueError("validation windows are not strictly time-ordered")
    return 3600.0 / dt


def pick_threshold(
    detector: str, scores: F64, alpha: float, margin_frac: float
) -> ThresholdReport:
    """Conservative empirical quantile with explicit small-sample fallback."""
    n = len(scores)
    if n < 10:
        raise ValueError(f"{detector}: {n} validation windows is not a calibration")
    ordered = np.sort(scores)
    k = math.ceil((n + 1) * (1.0 - alpha))  # 1-indexed order statistic
    if k <= n:
        threshold = float(ordered[k - 1])
        method = "quantile"
        alpha_effective = (n + 1 - k) / (n + 1)
    else:
        top = float(ordered[-1])
        median = float(np.median(ordered))
        threshold = top + margin_frac * max(top - median, 1e-12)
        method = "max_margin"
        alpha_effective = 1.0 / (n + 1)  # exceedance bound of the sample max
    exceed = int((scores > threshold).sum())
    return ThresholdReport(
        detector=detector,
        threshold=threshold,
        method=method,
        alpha_requested=alpha,
        alpha_effective=alpha_effective,
        fp_upper_95=3.0 / n,
        n_val=n,
        val_exceedances=exceed,
    )


def count_events(flags: NDArray[np.bool_], open_after: int) -> int:
    """Replay the service's persistence rule over a flag sequence."""
    events = 0
    run = 0
    armed = True
    for flagged in flags:
        run = run + 1 if flagged else 0
        if not flagged:
            armed = True
        if armed and run >= open_after:
            events += 1
            armed = False  # one event per contiguous run
    return events


def calibrate(
    if_scores: F64, ae_scores: F64, t_end: F64, cfg: CalibrationConfig
) -> CalibrationResult:
    order = np.argsort(t_end)
    if_scores, ae_scores, t_end = if_scores[order], ae_scores[order], t_end[order]
    rate = windows_per_hour(t_end)
    alpha_total = cfg.budget_fa_per_hour / rate
    alpha = alpha_total / cfg.n_detectors
    rep_if = pick_threshold("iforest", if_scores, alpha, cfg.margin_frac)
    rep_ae = pick_threshold("lstm_ae", ae_scores, alpha, cfg.margin_frac)
    flags = (if_scores > rep_if.threshold) | (ae_scores > rep_ae.threshold)
    return CalibrationResult(
        iforest=rep_if,
        ae=rep_ae,
        windows_per_hour=rate,
        alpha_total=alpha_total,
        persistence_open=cfg.persistence_open,
        val_events=count_events(flags, cfg.persistence_open),
        n_val_needed=math.ceil(1.0 / alpha) - 1,
    )


def format_report(result: CalibrationResult) -> str:
    lines = [
        "calibration report",
        "------------------",
        f"validation windows   : {result.iforest.n_val} "
        f"({result.windows_per_hour / 60.0:.1f} windows/min)",
        f"false-alarm budget   : -> alpha_total {result.alpha_total:.2e}"
        f" ({result.alpha_total / 2:.2e} per detector, OR-fused)",
    ]
    for rep in (result.iforest, result.ae):
        lines.append(
            f"{rep.detector:<21}: thr={rep.threshold:.6g} [{rep.method}] "
            f"alpha<={rep.alpha_effective:.2e} (95% UB {rep.fp_upper_95:.2e}) "
            f"val exceedances={rep.val_exceedances}"
        )
    if result.iforest.method == "max_margin" or result.ae.method == "max_margin":
        lines.append(
            f"NOTE: requested budget needs >= {result.n_val_needed} clean val windows; "
            f"threshold set above val max instead - budget is a target, "
            f"the alpha bounds above are what the data certifies."
        )
    lines.append(
        f"persistence k={result.persistence_open}    : "
        f"{result.val_events} event(s) on the validation stream (target 0)"
    )
    return "\n".join(lines)


def save(result: CalibrationResult, path: Path) -> None:
    payload = {
        "iforest": dataclasses.asdict(result.iforest),
        "ae": dataclasses.asdict(result.ae),
        "windows_per_hour": result.windows_per_hour,
        "alpha_total": result.alpha_total,
        "persistence_open": result.persistence_open,
        "val_events": result.val_events,
        "n_val_needed": result.n_val_needed,
    }
    path.write_text(json.dumps(payload, indent=2) + "\n")


def load_thresholds(path: Path) -> tuple[float, float]:
    payload = json.loads(path.read_text())
    return float(payload["iforest"]["threshold"]), float(payload["ae"]["threshold"])
