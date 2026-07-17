#!/usr/bin/env python3
"""Capture fused windows to disk for training.

Runs skysentry-core in --no-score --dump-windows mode, replays a flight into
it at high speed, and leaves a varint-delimited protobuf Window stream behind.
Training data therefore passes through the exact same ingest/fusion/windowing
code as live scoring - no separately-implemented Python featurization that
could drift from production.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

import _proc

from skysentry_ml.gen.skysentry.v1 import telemetry_pb2 as pb


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument("--log", type=Path, help="ULog file to capture from")
    src.add_argument("--synth", type=float, metavar="SECONDS")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--stride", type=int, default=16)
    parser.add_argument("--rows", type=int, default=64)
    parser.add_argument("--speed", type=float, default=40.0)
    parser.add_argument("--seed", type=int, default=1, help="synth flight seed")
    args = parser.parse_args()

    args.out.parent.mkdir(parents=True, exist_ok=True)
    udp, http = _proc.free_port(), _proc.free_port()
    core = subprocess.Popen(
        [
            str(_proc.core_binary()),
            "--listen", f"127.0.0.1:{udp}",
            "--http", f"127.0.0.1:{http}",
            "--no-score",
            "--dump-windows", str(args.out),
            "--rows", str(args.rows),
            "--stride", str(args.stride),
        ]
    )
    try:
        _proc.wait_healthy(f"127.0.0.1:{http}", 10.0)
        replay_cmd = [sys.executable, str(_proc.REPLAY), "--dest", f"127.0.0.1:{udp}",
                      "--speed", str(args.speed), "--faults", "none"]
        if args.log is not None:
            replay_cmd.insert(2, str(args.log))
        else:
            replay_cmd += ["--synth", str(args.synth), "--seed", str(args.seed)]
        subprocess.run(replay_cmd, check=True)
        time.sleep(0.5)  # let the last datagrams drain through the fuser
        status = pb.Status()
        status.ParseFromString(_proc.fetch(f"127.0.0.1:{http}", "/api/v1/status"))
        print(
            f"capture: packets={status.packets} frames={status.frames} "
            f"parse_errors={status.parse_errors} -> {args.out}"
        )
        if status.frames == 0:
            print("capture: no frames fused - check the replay source", file=sys.stderr)
            return 1
    finally:
        _proc.terminate(core)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
