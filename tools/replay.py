#!/usr/bin/env python3
"""Replay a PX4 ULog (or a synthetic flight) as MAVLink telemetry over UDP.

The tool decimates selected ULog topics onto a fixed-rate grid (default 10 Hz,
sample-and-hold, i.e. "latest value at tick" - what a telemetry radio would
send), optionally injects labeled fault segments, then streams the grid as
MAVLink v2 messages with realistic per-message cadences:

    ATTITUDE            10 Hz
    LOCAL_POSITION_NED  10 Hz
    SERVO_OUTPUT_RAW     5 Hz
    VIBRATION            2 Hz
    BATTERY_STATUS       1 Hz
    HEARTBEAT            1 Hz

Timestamps (time_boot_ms) always carry *flight time* from the source log, so
downstream event timestamps line up with the emitted fault labels no matter
what --speed is used for wall-clock pacing.

Vibration is computed from raw accelerometer data (rolling std over ~0.5 s per
axis) because the pyulog sample logs predate PX4's vehicle_imu_status metrics;
computing it ourselves works uniformly across old and new logs.

Usage:
    replay.py data/flight.ulg --speed 5 --faults default --labels-out runs/labels.json
    replay.py --synth 900 --seed 3 --faults default --labels-out runs/labels.json
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

os.environ.setdefault("MAVLINK20", "1")  # must be set before importing mavutil
from pymavlink import mavutil  # noqa: E402

F64 = NDArray[np.float64]

GRID_HZ_DEFAULT = 10.0
# Raw streams carried on the grid. The Rust service derives its 15 fused
# channels from the *messages*, so faults are injected here, on raw values.
STREAMS = [
    "roll", "pitch", "yaw", "roll_rate", "pitch_rate", "yaw_rate",
    "x", "y", "z", "vx", "vy", "vz",
    "batt_v", "batt_a", "vib_x", "vib_y", "vib_z",
    "m1", "m2", "m3", "m4",
]


@dataclass
class Flight:
    """A flight decimated onto a fixed-rate time grid."""

    t: F64  # seconds, source-log time base (monotonic)
    streams: dict[str, F64]
    rate_hz: float
    source: str

    @property
    def duration(self) -> float:
        return float(self.t[-1] - self.t[0]) if len(self.t) > 1 else 0.0

    def trimmed(self, margin_s: float) -> Flight:
        """Drop `margin_s` seconds at both ends (mission-phase gating).

        Spin-up and touchdown transients are *expected* one-off dynamics, not
        anomalies worth alarming on; a real deployment would gate on flight
        phase (arming state + altitude). Keeping them out of both training
        and replay keeps the monitored envelope consistent.
        """
        if margin_s <= 0.0 or self.duration <= 2.0 * margin_s + 1.0:
            return self
        mask = (self.t >= self.t[0] + margin_s) & (self.t <= self.t[-1] - margin_s)
        return Flight(
            t=self.t[mask],
            streams={k: v[mask] for k, v in self.streams.items()},
            rate_hz=self.rate_hz,
            source=self.source,
        )


@dataclass
class Fault:
    kind: str  # vib | batt_sag | osc
    t_start: float  # absolute, same time base as Flight.t
    t_end: float
    severity: float = 1.0

    def as_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "t_start": round(self.t_start, 3),
            "t_end": round(self.t_end, 3),
            "severity": self.severity,
        }


# --------------------------------------------------------------------------
# ULog loading
# --------------------------------------------------------------------------

def _quat_to_roll_pitch_yaw(q: F64) -> tuple[F64, F64, F64]:
    """PX4 quaternion order is [w, x, y, z]."""
    w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    roll = np.arctan2(2.0 * (w * x + y * z), 1.0 - 2.0 * (x * x + y * y))
    pitch = np.arcsin(np.clip(2.0 * (w * y - z * x), -1.0, 1.0))
    yaw = np.arctan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
    return roll, pitch, yaw


def _hold(t_src: F64, v_src: F64, t_grid: F64) -> F64:
    """Sample-and-hold resampling: value of the latest sample at each tick."""
    idx = np.searchsorted(t_src, t_grid, side="right") - 1
    return np.asarray(v_src[np.clip(idx, 0, len(v_src) - 1)], dtype=np.float64)


def _rolling_std(t: F64, v: F64, window_s: float) -> F64:
    """O(n) rolling std via cumulative sums; window is trailing in time."""
    n = len(v)
    c1 = np.concatenate([[0.0], np.cumsum(v)])
    c2 = np.concatenate([[0.0], np.cumsum(v * v)])
    lo = np.searchsorted(t, t - window_s, side="left")
    hi = np.arange(1, n + 1)
    cnt = np.maximum(hi - lo, 1)
    mean = (c1[hi] - c1[lo]) / cnt
    var = (c2[hi] - c2[lo]) / cnt - mean * mean
    return np.asarray(np.sqrt(np.clip(var, 0.0, None)), dtype=np.float64)


def _field(data: dict[str, F64], *names: str) -> F64 | None:
    for n in names:
        if n in data:
            return np.asarray(data[n], dtype=np.float64)
    return None


def load_ulog(path: Path, rate_hz: float, trim_armed: bool = True) -> Flight:
    """Decimate the topics we need onto a fixed grid, tolerating both the old
    (2016-era: rates inside vehicle_attitude) and the current PX4 topic layout
    (rates in vehicle_angular_velocity)."""
    from pyulog import ULog  # imported lazily: --synth must work without a log

    topics = [
        "vehicle_attitude", "vehicle_angular_velocity", "vehicle_local_position",
        "battery_status", "actuator_outputs", "sensor_combined", "vehicle_status",
    ]
    ulog = ULog(str(path), message_name_filter_list=topics)

    def get(name: str) -> Any | None:
        insts = [d for d in ulog.data_list if d.name == name]
        if not insts:
            return None
        return max(insts, key=lambda d: len(d.data["timestamp"]))

    att = get("vehicle_attitude")
    if att is None:
        raise SystemExit(f"{path}: no vehicle_attitude topic - cannot replay")
    t_att = att.data["timestamp"] / 1e6

    t0, t1 = float(t_att[0]), float(t_att[-1])
    if trim_armed:
        status = get("vehicle_status")
        if status is not None:
            ts = status.data["timestamp"] / 1e6
            armed = status.data["arming_state"] == 2  # ARMING_STATE_ARMED
            if armed.any():
                spans = _bool_spans(ts, armed)
                s0, s1 = max(spans, key=lambda s: s[1] - s[0])
                t0, t1 = max(t0, s0), min(t1, s1)

    grid = np.arange(t0, t1, 1.0 / rate_hz)
    out: dict[str, F64] = {}

    q = np.stack([att.data[f"q[{i}]"] for i in range(4)], axis=1).astype(np.float64)
    roll, pitch, yaw = _quat_to_roll_pitch_yaw(q)
    out["roll"], out["pitch"], out["yaw"] = (
        _hold(t_att, roll, grid), _hold(t_att, pitch, grid), _hold(t_att, yaw, grid))

    # Body rates: prefer the dedicated topic, fall back to old attitude fields.
    ang = get("vehicle_angular_velocity")
    if ang is not None:
        t_ang = ang.data["timestamp"] / 1e6
        for axis, name in enumerate(("roll_rate", "pitch_rate", "yaw_rate")):
            out[name] = _hold(t_ang, np.asarray(ang.data[f"xyz[{axis}]"], np.float64), grid)
    else:
        for src, name in (("rollspeed", "roll_rate"), ("pitchspeed", "pitch_rate"),
                          ("yawspeed", "yaw_rate")):
            out[name] = _hold(t_att, np.asarray(att.data[src], np.float64), grid)

    pos = get("vehicle_local_position")
    if pos is not None:
        t_pos = pos.data["timestamp"] / 1e6
        for name in ("x", "y", "z", "vx", "vy", "vz"):
            out[name] = _hold(t_pos, np.asarray(pos.data[name], np.float64), grid)
    else:
        for name in ("x", "y", "z", "vx", "vy", "vz"):
            out[name] = np.zeros_like(grid)

    batt = get("battery_status")
    if batt is not None:
        t_b = batt.data["timestamp"] / 1e6
        v = _field(batt.data, "voltage_filtered_v", "voltage_v")
        a = _field(batt.data, "current_filtered_a", "current_a")
        out["batt_v"] = _hold(t_b, v, grid) if v is not None else np.full_like(grid, 15.8)
        out["batt_a"] = _hold(t_b, a, grid) if a is not None else np.zeros_like(grid)
    else:
        print(f"note: {path.name} has no battery_status; holding nominal 15.8 V",
              file=sys.stderr)
        out["batt_v"] = np.full_like(grid, 15.8)
        out["batt_a"] = np.zeros_like(grid)

    sens = get("sensor_combined")
    if sens is not None:
        t_s = sens.data["timestamp"] / 1e6
        for axis, name in enumerate(("vib_x", "vib_y", "vib_z")):
            acc = np.asarray(sens.data[f"accelerometer_m_s2[{axis}]"], np.float64)
            out[name] = _hold(t_s, _rolling_std(t_s, acc, 0.5), grid)
    else:
        for name in ("vib_x", "vib_y", "vib_z"):
            out[name] = np.full_like(grid, 0.5)

    act = get("actuator_outputs")
    if act is not None:
        t_a = act.data["timestamp"] / 1e6
        motors = [_hold(t_a, np.asarray(act.data[f"output[{i}]"], np.float64), grid)
                  for i in range(4)]
        peak = max(float(np.nanmax(m)) for m in motors)
        if peak <= 2.0:  # normalized [-1, 1] outputs (newer PX4): map to PWM us
            motors = [1000.0 + 1000.0 * np.clip(m, 0.0, 1.0) for m in motors]
        for i, m in enumerate(motors):
            out[f"m{i + 1}"] = m
    else:
        for i in range(4):
            out[f"m{i + 1}"] = np.full_like(grid, 1500.0)

    for name in STREAMS:  # NaNs (e.g. invalid local position) break everything later
        np.nan_to_num(out[name], copy=False)
    return Flight(t=grid, streams=out, rate_hz=rate_hz, source=path.name)


def _bool_spans(t: F64, mask: NDArray[np.bool_]) -> list[tuple[float, float]]:
    """Contiguous [t_start, t_end] spans where mask is true."""
    spans: list[tuple[float, float]] = []
    start: float | None = None
    for i, m in enumerate(mask):
        if m and start is None:
            start = float(t[i])
        elif not m and start is not None:
            spans.append((start, float(t[i])))
            start = None
    if start is not None:
        spans.append((start, float(t[-1])))
    return spans


# --------------------------------------------------------------------------
# Synthetic flight (fallback path: no log files, no network required)
# --------------------------------------------------------------------------

def synth_flight(duration_s: float, rate_hz: float, seed: int) -> Flight:
    """A plausible multirotor hover/cruise flight: smooth pseudo-random velocity
    field, small correlated attitude, load-dependent battery model, per-motor
    noise. Deterministic for a given seed. Clearly synthetic - documented as
    such - but shaped so the detectors face realistic correlations."""
    rng = np.random.default_rng(seed)
    n = int(duration_s * rate_hz)
    t = np.arange(n) / rate_hz

    def slow(amp: float, periods: tuple[float, ...]) -> F64:
        v = np.zeros(n)
        for p in periods:
            v += rng.uniform(0.3, 1.0) * np.sin(2 * np.pi * t / p + rng.uniform(0, 6.28))
        return np.asarray(amp * v / len(periods), dtype=np.float64)

    def ema(v: F64, alpha: float) -> F64:
        o = np.empty_like(v)
        acc = v[0]
        for i, x in enumerate(v):
            acc = alpha * x + (1 - alpha) * acc
            o[i] = acc
        return o

    envelope = np.clip(np.minimum(t / 20.0, (t[-1] - t) / 20.0), 0.0, 1.0)  # takeoff/land

    out: dict[str, F64] = {}
    out["vx"] = slow(3.0, (61, 137, 29)) * envelope
    out["vy"] = slow(3.0, (73, 101, 41)) * envelope
    out["vz"] = slow(0.8, (53, 89)) * envelope
    out["x"] = np.cumsum(out["vx"]) / rate_hz
    out["y"] = np.cumsum(out["vy"]) / rate_hz
    out["z"] = -15.0 * envelope + np.cumsum(out["vz"]) / rate_hz

    accel_proxy = np.gradient(out["vx"], t) ** 2 + np.gradient(out["vy"], t) ** 2
    out["roll"] = ema(0.10 * slow(1.0, (31, 17)) + rng.normal(0, 0.01, n), 0.3) * envelope
    out["pitch"] = ema(0.10 * slow(1.0, (37, 23)) + rng.normal(0, 0.01, n), 0.3) * envelope
    out["yaw"] = np.unwrap(np.cumsum(slow(0.02, (97,))))
    for src, dst in (("roll", "roll_rate"), ("pitch", "pitch_rate"), ("yaw", "yaw_rate")):
        out[dst] = np.gradient(out[src], t) + rng.normal(0, 0.008, n)

    load = 1500.0 + 40.0 * ema(accel_proxy, 0.2) + 60.0 * np.abs(out["vz"])
    hover = np.where(envelope > 0.02, load, 1000.0)
    for i in range(4):
        out[f"m{i + 1}"] = hover + ema(rng.normal(0, 14.0, n), 0.4)

    amps = 8.0 + 6.0 * (np.mean([out[f"m{i+1}"] for i in range(4)], axis=0) - 1500.0) / 500.0
    out["batt_a"] = np.where(envelope > 0.02, amps, 0.4)
    ocv = 16.8 - 1.2 * (np.cumsum(out["batt_a"]) / rate_hz) / (3600.0 * 5.2 / 4.0)
    out["batt_v"] = ocv - 0.028 * out["batt_a"] + rng.normal(0, 0.01, n)

    vib_base = 0.45 + 0.25 * (hover - 1000.0) / 1000.0
    for name in ("vib_x", "vib_y", "vib_z"):
        out[name] = np.abs(vib_base * (1.0 + 0.2 * slow(1.0, (19, 47))) +
                           ema(rng.normal(0, 0.05, n), 0.5))
    return Flight(t=t, streams=out, rate_hz=rate_hz, source=f"synthetic(seed={seed})")


# --------------------------------------------------------------------------
# Fault injection
# --------------------------------------------------------------------------

def _fault_env(t: F64, f: Fault) -> F64:
    """Raised-cosine on/off envelope inside the fault segment, 0 elsewhere."""
    dur = f.t_end - f.t_start
    ramp = min(2.0, 0.2 * dur)
    x = np.zeros_like(t)
    inside = (t >= f.t_start) & (t <= f.t_end)
    ti = t[inside]
    up = np.clip((ti - f.t_start) / ramp, 0.0, 1.0)
    down = np.clip((f.t_end - ti) / ramp, 0.0, 1.0)
    x[inside] = 0.5 * (1 - np.cos(np.pi * up)) * 0.5 * (1 - np.cos(np.pi * down))
    return x


def apply_fault(flight: Flight, f: Fault, rng: np.random.Generator) -> None:
    """Mutate raw streams inside the fault segment. Each fault perturbs the
    physically-correlated set of channels, not a single series."""
    t, s = flight.t, flight.streams
    env = _fault_env(t, f) * f.severity
    if f.kind == "vib":
        # Motor imbalance / prop damage: broadband vibration + rate jitter,
        # motors work slightly differentially. Damaged props typically raise
        # vibration metrics by high single-digit factors, not percentages.
        for name in ("vib_x", "vib_y", "vib_z"):
            s[name] *= 1.0 + 6.0 * env
        for name in ("roll_rate", "pitch_rate"):
            s[name] += env * rng.normal(0, 0.05, len(t))
        wob = env * 25.0 * np.sin(2 * np.pi * 1.7 * t)
        s["m1"] += wob
        s["m3"] -= wob
    elif f.kind == "batt_sag":
        # Failing cell / connector: voltage sags under load, current rises.
        nominal = float(np.median(s["batt_v"]))
        s["batt_v"] -= 0.10 * nominal * env
        s["batt_a"] *= 1.0 + 0.5 * env
    elif f.kind == "osc":
        # Control instability: growing 2.2 Hz roll/pitch oscillation with the
        # analytic rate derivative and a differential motor response.
        fhz = 2.2
        amp = 0.12 * env
        ph = 2 * np.pi * fhz * t
        s["roll"] += amp * np.sin(ph)
        s["pitch"] += 0.7 * amp * np.sin(ph + 1.3)
        s["roll_rate"] += 2 * np.pi * fhz * amp * np.cos(ph)
        s["pitch_rate"] += 0.7 * 2 * np.pi * fhz * amp * np.cos(ph + 1.3)
        diff = 80.0 * amp * np.sin(ph + 0.5)
        s["m1"] += diff
        s["m2"] -= diff
        for name in ("vib_x", "vib_y", "vib_z"):
            s[name] *= 1.0 + 1.5 * amp
    else:
        raise SystemExit(f"unknown fault kind: {f.kind}")


def default_faults(flight: Flight, rng: np.random.Generator) -> list[Fault]:
    """Fault profile scaled to flight duration. Includes one deliberately mild
    battery sag (severity 0.35) as a near-threshold case: honest evaluation
    needs an example the detectors are *allowed* to miss."""
    t0, dur = float(flight.t[0]), flight.duration
    plan: list[tuple[str, float, float]] = []
    if dur >= 240:
        plan = [("vib", 0.18, 1.0), ("batt_sag", 0.38, 1.0),
                ("osc", 0.58, 1.0), ("batt_sag", 0.80, 0.35)]
    elif dur >= 120:
        plan = [("vib", 0.25, 1.0), ("batt_sag", 0.50, 1.0), ("osc", 0.75, 1.0)]
    else:
        plan = [("vib", 0.30, 1.0), ("osc", 0.65, 1.0)]
    faults = []
    for kind, frac, sev in plan:
        length = float(rng.uniform(10.0, 14.0))
        start = t0 + frac * dur + float(rng.uniform(-0.02, 0.02)) * dur
        faults.append(Fault(kind, start, min(start + length, t0 + dur - 5.0), sev))
    return faults


def load_faults_spec(path: Path, flight: Flight) -> list[Fault]:
    spec = json.loads(path.read_text())
    t0 = float(flight.t[0])
    return [Fault(f["kind"], t0 + f["at"], t0 + f["at"] + f["duration"],
                  f.get("severity", 1.0)) for f in spec["faults"]]


# --------------------------------------------------------------------------
# MAVLink streaming
# --------------------------------------------------------------------------

@dataclass
class StreamStats:
    packets: int = 0
    by_type: dict[str, int] = field(default_factory=dict)

    def count(self, name: str) -> None:
        self.packets += 1
        self.by_type[name] = self.by_type.get(name, 0) + 1


def stream(flight: Flight, dest: str, speed: float, quiet: bool = False) -> StreamStats:
    conn = mavutil.mavlink_connection(f"udpout:{dest}", source_system=1, source_component=1)
    mav = conn.mav
    s, t = flight.streams, flight.t
    stats = StreamStats()
    wall0 = time.monotonic()
    t0 = float(t[0])
    mv = mavutil.mavlink

    for i in range(len(t)):
        if speed > 0:
            lag = wall0 + (float(t[i]) - t0) / speed - time.monotonic()
            if lag > 0:
                time.sleep(lag)
        ms = int(float(t[i]) * 1000.0) & 0xFFFFFFFF
        us = int(float(t[i]) * 1e6) & 0xFFFFFFFFFFFFFFFF

        mav.attitude_send(ms, s["roll"][i], s["pitch"][i], s["yaw"][i],
                          s["roll_rate"][i], s["pitch_rate"][i], s["yaw_rate"][i])
        stats.count("ATTITUDE")
        mav.local_position_ned_send(ms, s["x"][i], s["y"][i], s["z"][i],
                                    s["vx"][i], s["vy"][i], s["vz"][i])
        stats.count("LOCAL_POSITION_NED")
        if i % 2 == 0:
            raw = [int(np.clip(s[f"m{k}"][i], 0, 65535)) for k in (1, 2, 3, 4)]
            mav.servo_output_raw_send(us & 0xFFFFFFFF, 0, *raw, 0, 0, 0, 0)
            stats.count("SERVO_OUTPUT_RAW")
        if i % 5 == 0:
            mav.vibration_send(us, s["vib_x"][i], s["vib_y"][i], s["vib_z"][i], 0, 0, 0)
            stats.count("VIBRATION")
        if i % 10 == 0:
            volts = [65535] * 10
            volts[0] = int(np.clip(s["batt_v"][i] * 1000.0, 0, 65534))
            mav.battery_status_send(
                0, mv.MAV_BATTERY_FUNCTION_ALL, mv.MAV_BATTERY_TYPE_LIPO,
                32767, volts, int(np.clip(s["batt_a"][i] * 100.0, -32768, 32767)),
                -1, -1, -1)
            stats.count("BATTERY_STATUS")
            mav.heartbeat_send(mv.MAV_TYPE_QUADROTOR, mv.MAV_AUTOPILOT_PX4,
                               0, 0, mv.MAV_STATE_ACTIVE)
            stats.count("HEARTBEAT")
        if not quiet and i > 0 and i % (int(flight.rate_hz) * 30) == 0:
            print(f"replay: t={float(t[i]) - t0:7.1f}s / {flight.duration:.1f}s",
                  file=sys.stderr)
    return stats


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------

def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("log", nargs="?", type=Path, help="ULog file to replay")
    src.add_argument("--synth", type=float, metavar="SECONDS",
                     help="generate a synthetic flight instead of reading a log")
    ap.add_argument("--dest", default="127.0.0.1:14550", help="UDP host:port")
    ap.add_argument("--speed", type=float, default=1.0,
                    help="wall-clock speedup factor; 0 = no pacing (max rate)")
    ap.add_argument("--rate", type=float, default=GRID_HZ_DEFAULT, help="grid rate, Hz")
    ap.add_argument("--faults", default="none",
                    help="'none', 'default', or a JSON spec file")
    ap.add_argument("--seed", type=int, default=7, help="rng seed (faults, synth)")
    ap.add_argument("--labels-out", type=Path, help="write applied fault labels (JSON)")
    ap.add_argument("--no-trim", action="store_true",
                    help="do not trim the log to its longest armed span")
    ap.add_argument("--trim-margin", type=float, default=30.0,
                    help="seconds cut from both ends of the flight "
                         "(mission-phase gating; 0 disables)")
    args = ap.parse_args()

    if args.speed < 0:
        ap.error("--speed must be >= 0")
    if args.synth is not None:
        flight = synth_flight(args.synth, args.rate, args.seed)
    else:
        flight = load_ulog(args.log, args.rate, trim_armed=not args.no_trim)
    flight = flight.trimmed(args.trim_margin)
    print(f"replay: {flight.source}: {flight.duration:.1f}s at {flight.rate_hz:g} Hz "
          f"({len(flight.t)} ticks), speed x{args.speed:g}", file=sys.stderr)

    rng = np.random.default_rng(args.seed)
    faults: list[Fault] = []
    if args.faults == "default":
        faults = default_faults(flight, rng)
    elif args.faults != "none":
        faults = load_faults_spec(Path(args.faults), flight)
    for f in faults:
        apply_fault(flight, f, rng)
        print(f"replay: fault {f.kind:9s} sev={f.severity:.2f} "
              f"t=[{f.t_start:.1f}, {f.t_end:.1f}]", file=sys.stderr)

    if args.labels_out:
        args.labels_out.parent.mkdir(parents=True, exist_ok=True)
        args.labels_out.write_text(json.dumps({
            "source": flight.source,
            "rate_hz": flight.rate_hz,
            "t_start": float(flight.t[0]),
            "t_end": float(flight.t[-1]),
            "faults": [f.as_dict() for f in faults],
        }, indent=2))

    stats = stream(flight, args.dest, args.speed)
    print(f"replay: done, {stats.packets} packets "
          f"({', '.join(f'{k}:{v}' for k, v in sorted(stats.by_type.items()))})",
          file=sys.stderr)


if __name__ == "__main__":
    main()
