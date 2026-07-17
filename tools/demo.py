#!/usr/bin/env python3
"""End-to-end demo: replay a flight with injected faults into the live
service, stream anomaly events to the console, then score the detections
against the injected ground truth.

All timestamps are flight time (from the log), so the evaluation is
independent of the wall-clock --speed used for pacing.
"""

from __future__ import annotations

import argparse
import json
import statistics
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import _proc

from skysentry_ml.gen.skysentry.v1 import telemetry_pb2 as pb

# Attribution window around a fault segment. Effects trail the fault by up to
# one window length + stride (any window overlapping the fault's offset edge -
# e.g. the voltage *recovery* ramp - still carries fault-caused signal), so
# the right pad is 6.4 + 1.6 s. Alarms more than 1 s before onset are real
# false positives; nothing has happened yet.
PRE_PAD_S = 1.0
POST_PAD_S = 8.0


@dataclass
class FaultOutcome:
    fault: dict[str, Any]
    events: list[pb.AnomalyEvent]

    @property
    def detected(self) -> bool:
        return bool(self.events)

    @property
    def latency(self) -> float | None:
        """Fault onset -> first alarm, in flight time. Includes the window
        fill and the k-window persistence delay - the number an operator
        would actually experience."""
        if not self.events:
            return None
        return min(e.alarm_t for e in self.events) - float(self.fault["t_start"])


def overlaps(event: pb.AnomalyEvent, fault: dict[str, Any]) -> bool:
    return (
        event.t_start <= float(fault["t_end"]) + POST_PAD_S
        and event.t_end >= float(fault["t_start"]) - PRE_PAD_S
    )


def evaluate(
    events: list[pb.AnomalyEvent], faults: list[dict[str, Any]]
) -> tuple[list[FaultOutcome], list[pb.AnomalyEvent]]:
    outcomes = [
        FaultOutcome(f, [e for e in events if overlaps(e, f)]) for f in faults
    ]
    false_alarms = [e for e in events if not any(overlaps(e, f) for f in faults)]
    return outcomes, false_alarms


def print_summary(log: pb.EventLog, faults: list[dict[str, Any]]) -> None:
    events = list(log.events)
    outcomes, false_alarms = evaluate(events, faults)
    bar = "=" * 78
    print(f"\n{bar}\nSkySentry demo summary\n{bar}")
    print(f"{'#':>2}  {'fault':<10} {'sev':>4}  {'t (flight)':<18} {'detected':<9} "
          f"{'latency':>8}  events")
    for i, oc in enumerate(outcomes, 1):
        f = oc.fault
        span = f"[{f['t_start']:.1f}, {f['t_end']:.1f}]"
        if oc.detected:
            ids = ",".join(f"#{e.id}" for e in oc.events)
            lat = f"{oc.latency:+.1f}s"
            print(f"{i:>2}  {f['kind']:<10} {f['severity']:>4.2f}  {span:<18} "
                  f"{'YES':<9} {lat:>8}  {ids}")
        else:
            print(f"{i:>2}  {f['kind']:<10} {f['severity']:>4.2f}  {span:<18} "
                  f"{'no':<9} {'-':>8}  -")
    for e in false_alarms:
        print(f"    false alarm: event #{e.id} t=[{e.t_start:.1f}, {e.t_end:.1f}] "
              f"peak_if={e.peak_if:.3f} peak_ae={e.peak_ae:.3f}")

    detected = sum(oc.detected for oc in outcomes)
    true_events = len(events) - len(false_alarms)
    precision = true_events / len(events) if events else 1.0
    recall = detected / len(outcomes) if outcomes else 1.0
    latencies = [oc.latency for oc in outcomes if oc.latency is not None]
    lat_str = f"{statistics.median(latencies):+.1f}s" if latencies else "n/a"
    print(f"\nprecision {true_events}/{len(events)} = {precision:.2f}   "
          f"recall {detected}/{len(outcomes)} = {recall:.2f}   median latency {lat_str}")
    s = log.status
    print(f"service: packets={s.packets} frames={s.frames} scored={s.windows_scored} "
          f"skipped={s.windows_skipped} parse_errors={s.parse_errors} "
          f"score_errors={s.score_errors}")
    print(bar)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument("--log", type=Path, help="ULog flight to replay")
    src.add_argument("--synth", type=float, metavar="SECONDS")
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--speed", type=float, default=10.0)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--labels-out", type=Path, default=Path("runs/demo_labels.json"))
    args = parser.parse_args()

    udp, http = _proc.free_port(), _proc.free_port()
    core_cmd = [
        str(_proc.core_binary()),
        "--listen", f"127.0.0.1:{udp}",
        "--http", f"127.0.0.1:{http}",
        "--model-dir", str(args.model_dir),
    ]
    for p in _proc.python_paths():
        core_cmd += ["--python-path", p]
    core = subprocess.Popen(core_cmd)  # inherits stdout/stderr: events stream live
    try:
        print("demo: waiting for the scorer to load models ...", flush=True)
        _proc.wait_healthy(f"127.0.0.1:{http}", 60.0)
        replay_cmd = [
            sys.executable, str(_proc.REPLAY),
            "--dest", f"127.0.0.1:{udp}",
            "--speed", str(args.speed),
            "--faults", "default",
            "--seed", str(args.seed),
            "--labels-out", str(args.labels_out),
        ]
        if args.log is not None:
            replay_cmd.insert(2, str(args.log))
        else:
            replay_cmd += ["--synth", str(args.synth)]
        subprocess.run(replay_cmd, check=True)
        time.sleep(2.0)  # final windows: drain fuser + scorer
        log = pb.EventLog()
        log.ParseFromString(_proc.fetch(f"127.0.0.1:{http}", "/api/v1/events"))
        faults = json.loads(args.labels_out.read_text())["faults"]
        print_summary(log, faults)
    finally:
        _proc.terminate(core)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
