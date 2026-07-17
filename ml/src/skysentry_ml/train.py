"""Train and calibrate the detectors from captured window streams.

Inputs are capture files written by `skysentry-core --dump-windows` - the
training data flows through the exact same UDP/fusion/windowing path as live
scoring, which is the cheapest possible insurance against train/serve skew.

Two captures of the same normal flight(s) are expected:
  --train-windows  dense stride (default 4) for training volume
  --val-windows    production stride (16) so calibration sees the same
                   window-overlap statistics the live service produces

With `--val-mode split` (default, for when only one flight is available) the
flight is split in *time*: everything before the split point trains,
everything after it calibrates, and windows straddling the boundary are
dropped from both sides. With `--val-mode full` the validation capture is a
separate flight and is used whole. Either way, a further tail of the
training set is held out for the autoencoder's early stopping, so no window
influences both weight selection and threshold selection.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from skysentry_ml import calibration, detectors, features, windows_io

F32 = NDArray[np.float32]
F64 = NDArray[np.float64]


def time_split(
    t_start: F64, t_end: F64, split_frac: float
) -> tuple[NDArray[np.bool_], NDArray[np.bool_], float]:
    """Masks for (fully-before, fully-after) a time split point."""
    t0 = float(t_start.min())
    t1 = float(t_end.max())
    t_split = t0 + split_frac * (t1 - t0)
    return t_end <= t_split, t_start >= t_split, t_split


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-windows", type=Path, nargs="+", required=True,
                        help="dense-stride capture files (training)")
    parser.add_argument("--val-windows", type=Path, nargs="+", required=True,
                        help="production-stride capture files (calibration)")
    parser.add_argument("--check-windows", type=Path, nargs="*", default=[],
                        help="optional cross-flight captures: report drift, change nothing")
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--val-mode", choices=["split", "full"], default="split",
                        help="'split': val capture is the same flight, use its tail; "
                             "'full': val capture is a separate flight, use all of it")
    parser.add_argument("--split-frac", type=float, default=0.75,
                        help="time fraction of the flight used for training (split mode)")
    parser.add_argument("--budget-fa-per-hour", type=float, default=2.0)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)

    t_begin = time.monotonic()
    if args.val_mode == "split":
        # Each capture file is one flight with its own clock: split each
        # flight's tail off individually, then pool.
        if len(args.train_windows) != len(args.val_windows):
            print("error: split mode expects one --val-windows file per flight",
                  file=sys.stderr)
            return 1
        train_parts, val_parts = [], []
        for train_path, val_path in zip(args.train_windows, args.val_windows, strict=True):
            tw, tts, tte = windows_io.load_dataset([train_path])
            vw, vts, vte = windows_io.load_dataset([val_path])
            train_mask, _, t_split = time_split(tts, tte, args.split_frac)
            _, val_mask, _ = time_split(vts, vte, args.split_frac)
            train_parts.append((tw[train_mask], tts[train_mask], tte[train_mask]))
            val_parts.append((vw[val_mask], vts[val_mask], vte[val_mask]))
            print(f"{train_path.name}: split at t={t_split:.1f}s -> "
                  f"{train_mask.sum()} train / {val_mask.sum()} val windows")
        train_w, train_ts, train_te = (np.concatenate(p) for p in zip(*train_parts, strict=True))
        val_w, val_ts, val_te = (np.concatenate(p) for p in zip(*val_parts, strict=True))
    else:
        train_w, train_ts, train_te = windows_io.load_dataset(args.train_windows)
        val_w, val_ts, val_te = windows_io.load_dataset(args.val_windows)
        print(f"separate validation flight(s): {len(train_w)} train / {len(val_w)} val windows")
    if len(val_w) < 30:
        print("error: not enough validation windows after the split", file=sys.stderr)
        return 1

    # ---- IsolationForest on features
    feats_train = detectors.features_matrix(train_w, train_ts, train_te)
    iforest = detectors.fit_iforest(feats_train, seed=args.seed)

    # ---- LSTM autoencoder on standardized windows
    n_es = max(1, int(0.15 * len(train_w)))  # early-stop holdout: train tail
    channel_stds = features.fit_channel_stds(train_w[:-n_es])
    std_train = np.stack([features.standardize(w, channel_stds) for w in train_w])
    ae_cfg = detectors.AeConfig(channels=features.NUM_CHANNELS, seed=args.seed)
    ae, history = detectors.train_autoencoder(std_train[:-n_es], std_train[-n_es:], ae_cfg)
    print(f"autoencoder: {len(history)} epochs, best val loss {min(v for _, v in history):.5f}")

    # ---- Calibration on held-out production-stride windows
    feats_val = detectors.features_matrix(val_w, val_ts, val_te)
    if_val = detectors.iforest_scores(iforest, feats_val)
    std_val = np.stack([features.standardize(w, channel_stds) for w in val_w])
    ae_val = detectors.reconstruction_errors(ae, std_val)
    cfg = calibration.CalibrationConfig(budget_fa_per_hour=args.budget_fa_per_hour)
    result = calibration.calibrate(if_val, ae_val, val_te, cfg)
    print()
    print(calibration.format_report(result))

    # ---- Optional cross-flight drift check (different vehicle/flight)
    for path in args.check_windows:
        check_w, check_ts, check_te = windows_io.load_dataset([path])
        if_c = detectors.iforest_scores(iforest, detectors.features_matrix(
            check_w, check_ts, check_te))
        std_c = np.stack([features.standardize(w, channel_stds) for w in check_w])
        ae_c = detectors.reconstruction_errors(ae, std_c)
        flags = (if_c > result.iforest.threshold) | (ae_c > result.ae.threshold)
        events = calibration.count_events(flags, cfg.persistence_open)
        print(
            f"drift check {path.name}: {len(check_w)} windows, "
            f"{int(flags.sum())} flagged ({flags.mean():.1%}), {events} event(s) - "
            "expect elevated numbers on a different airframe; thresholds are per-platform"
        )

    detectors.save_artifacts(args.model_dir, iforest, ae, ae_cfg, channel_stds)
    calibration.save(result, args.model_dir / "calibration.json")
    print(f"\nartifacts written to {args.model_dir}/ in {time.monotonic() - t_begin:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
