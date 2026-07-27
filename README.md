# SkySentry

Streaming anomaly detection for drone telemetry, built to answer a question I
kept running into: **what does it actually take to run an ML monitor against a
live vehicle protocol, on one box, over a link you don't trust?**

Real PX4 flight logs are replayed as MAVLink over UDP. A Rust service ingests
the stream, fuses multi-rate messages into fixed windows with bounded memory,
and calls a Python scorer *in-process* through PyO3: an IsolationForest over
hand-built features plus a small LSTM autoencoder, both gated by explicitly
calibrated thresholds. Detected anomalies come out as events on the console
and over a protobuf HTTP API, and the demo scores them against fault segments
it injected into the replay - so precision, recall and alarm latency are
measured, not vibes.

```
 #  fault       sev  t (flight)         detected   latency  events
 1  vib        1.00  [833.8, 846.3]     YES          +4.1s  #1
 2  batt_sag   1.00  [867.9, 881.0]     YES          +5.2s  #2,#3,#4
 3  osc        1.00  [910.1, 921.3]     YES          +7.8s  #5

precision 5/5 = 1.00   recall 3/3 = 1.00   median latency +5.2s
service: packets=4443 frames=1530 scored=92 skipped=0 parse_errors=0 score_errors=0
```
*(`make demo`: faults injected into a held-out real flight the models never
saw. Small evaluation set - one flight, 3 injected faults, 5 events - and the
faults are synthetic, injected at known times, so read this as "the pipeline
works end to end and the numbers are computed honestly", not as a
generalization estimate. See [Limitations](#limitations-and-what-id-do-next).)*

**What this demonstrates:** an edge-ML path owned end to end - binary protocol
ingest, a bounded-memory streaming service in Rust, an in-process Rust/Python
boundary via PyO3, and detector thresholds derived from a stated false-alarm
budget instead of picked by eye.

Everything runs locally and offline after a one-time setup. No cloud, no
containers, no GPU.

## Architecture

```mermaid
flowchart LR
    subgraph replay["tools/replay.py"]
        A["PX4 ULog<br/>(pyulog)"] --> B["10 Hz grid +<br/>fault injection"]
        S["synthetic flight<br/>generator"] --> B
        B --> C["MAVLink v2<br/>(pymavlink)"]
    end
    C -- "UDP (lossy by design)" --> D
    subgraph core["skysentry-core (Rust)"]
        D["ingest thread<br/>(mavlink crate)"] --> E["FrameFuser<br/>5 msg types -> 15 channels"]
        E --> F["WindowBuilder<br/>64x15 ring, stride 16"]
        F -->|"latest-window mailbox"| I["scorer thread"]
        F -.->|"--dump-windows"| H[("capture .pb")]
        I --> J["EventTracker<br/>k=2 persistence"]
        J --> K["axum HTTP<br/>protobuf (Twirp-style)"]
    end
    I <-- "PyO3<br/>(embedded CPython)" --> L
    subgraph ml["skysentry-ml (Python)"]
        L["bridge.score()"] --> M["33 features -> IsolationForest"]
        L --> N["standardized window -><br/>LSTM autoencoder"]
        P[("calibration.json<br/>scaler, models")] --> L
    end
    H --> Q["skysentry-train:<br/>fit + calibrate"] --> P
```

One `.proto` file defines the wire schema for both languages: prost generates
the Rust types at build time, protoc generates the committed Python module.
The HTTP API returns raw protobuf over plain GET (Twirp-style) - debuggable
with `curl | protoc --decode`, no gRPC machinery for a single edge service.

## Quickstart

Needs: rustup toolchain, python3.13, protoc, ~2 GB disk (torch), macOS or
Linux. `uv` is used if present, plain venv/pip otherwise.

```sh
make setup        # venv + deps, release build, fetch 4 public logs (~72 MB, one-time)
make test         # cargo test (19) + pytest (33)
make train        # capture windows through the service, train + calibrate (~2 min)
make demo         # replay held-out flight with injected faults, live events + P/R summary
```

No network? The synthetic path exercises the identical pipeline end to end:

```sh
make train-synth && make demo-synth
```

`make demo SPEED=1` paces the replay in real time; the default is 10x.
Timestamps are flight time, so the evaluation is speed-independent.

Poke the API while a demo runs. The orchestrator picks a free port and the
service logs it at startup (`http api on http://127.0.0.1:<port>`):

```sh
curl -s localhost:<port>/api/v1/events | protoc --decode skysentry.v1.EventLog -I proto proto/skysentry/v1/telemetry.proto
```

## The pieces

**Replay (`tools/replay.py`).** Parses ULog with pyulog (old 2016-era and
current topic layouts), decimates onto a 10 Hz sample-and-hold grid, trims to
the armed mission phase, then streams MAVLink v2 at realistic per-message
cadences (ATTITUDE 10 Hz ... BATTERY_STATUS 1 Hz). Vibration is computed from
raw accelerometer data (rolling std) so old and new logs behave identically.
Fault injection mutates the *raw* streams - each fault perturbs the
physically-correlated channel set (an oscillation moves attitude, rates,
differential motor outputs and vibration together), and emits ground-truth
labels. A seeded synthetic generator produces the same stream shape with a
load-dependent battery model for the no-downloads path.

**Service (`core/`).** Three OS threads. The ingest thread does blocking
MAVLink recv, fuses the newest value of every channel into a frame per
ATTITUDE message (frames only start once every message group has reported -
no made-up zeros), and pushes a bounded ring; every 16th frame it snapshots a
64x15 window. The scorer thread drains a **latest-window mailbox**: if Python
is ever slower than the stream, the mailbox overwrites and counts skips
instead of queueing lag - on a monitoring box, a fresh verdict beats a
complete-but-late one, and the counter makes the loss observable. The tokio
thread serves `/healthz` (503 until models are warm), `/api/v1/status` and
`/api/v1/events`. Events open after k=2 consecutive flagged windows and close
after 2 clean ones - standard alarm hysteresis, costing one stride of latency.

**The PyO3 boundary (`core/src/score.rs` + `ml/.../bridge.py`).** Python is
embedded, not a sidecar: one process to deploy, no serialization hop, no
half-alive states. The costs are taken knowingly - the GIL serializes scoring
(fine: one scorer thread by design) and libpython lives in the service's
address space. The boundary itself is two calls - `load_scorer(dir)` once,
`score(values, rows, cols) -> (if, ae, flagged)` per window - carrying only
primitives, so both sides can test it exactly. `load_scorer(":echo:")`
returns a stdlib-only stub the Rust tests use to verify marshalling without
numpy or model files. Python errors cross the boundary with their traceback
attached; a scorer that raises mid-flight is counted (`score_errors`), logged
and survived.

**Detectors (`ml/`).** The IsolationForest sees 33 deliberately *level-free*
features per window (per-channel std and range, battery-voltage slope, 1-4 Hz
band energy in the body rates) - absolute levels drift between flights of the
same airframe and turned out to be pure false-alarm fuel (see field notes).
The LSTM autoencoder (15 -> 32 LSTM -> 16 latent, reconstructed back; ~30k
parameters, CPU, single thread) sees per-window-centered, globally-scaled raw
windows and catches temporal shapes the features don't anticipate. Training
is seeded and deterministic end to end; same inputs, same artifacts.

## Threshold calibration

A detector without a defensible operating point is a demo, not a monitor.
The procedure (`ml/src/skysentry_ml/calibration.py`) is deliberately boring:

1. State a false-alarm budget: **2 alarms per flight-hour** by default.
2. Convert it to a per-window exceedance probability via the measured window
   rate (37.5/min -> `alpha_total = 8.9e-4`), split Bonferroni-style across
   the two OR-fused detectors.
3. Set each threshold at a conservative empirical quantile of the detector's
   scores on *clean validation windows*: the order statistic
   `k = ceil((n+1)(1-alpha))`, whose exceedance probability is provably
   `<= alpha` with no distributional assumptions. Flight-score tails are not
   Gaussian; nothing here pretends they are.
4. **Finite-sample honesty.** With n validation windows nothing below
   `alpha = 1/(n+1)` is certifiable. The real-data pipeline (158 val windows
   from two flights) cannot certify the 2/h budget - so the calibration
   report *says so*, falls back to `max + 0.25*(max - median)`, and reports
   the achievable bound plus a rule-of-three 95% upper confidence bound
   instead of inventing a point estimate:

   ```
   iforest : thr=0.671446 [max_margin] alpha<=6.29e-03 (95% UB 1.90e-02) val exceedances=0
   NOTE: requested budget needs >= 2250 clean val windows; threshold set above
   val max instead - budget is a target, the alpha bounds above are what the
   data certifies.
   ```

   The synthetic pipeline, with a separate 65-minute validation flight (2396
   windows), certifies the same budget through the quantile path proper.
5. Persistence (k=2) is *not* squared into a fake event-level rate -
   overlapping windows are correlated. Instead the event rule is replayed
   over the validation stream and the observed count reported (0 on both
   pipelines), and calibration also scores a *different airframe* as a drift
   check: 23% of its windows flag, which is exactly why thresholds are
   per-platform and the report keeps saying so.

## Design decisions

- **Rust for the always-on path.** Predictable memory (every buffer in the
  service has a fixed cap - ring, mailbox, event log, score tail), no GC
  pauses between a fault and its alarm, and the borrow checker keeping three
  threads honest. `unsafe_code = "forbid"`.
- **UDP in, loss tolerated.** Telemetry links drop packets; the design treats
  that as normal. Fusion is sample-and-hold over whatever arrives, parse
  errors are counted rather than fatal, and nothing ever blocks the socket.
- **Backpressure = freshest wins.** The single-slot mailbox is the whole
  backpressure story: bounded, latest-value, skip-counting. Simple enough to
  unit-test exhaustively, strong enough for a degraded edge box.
- **Training data flows through production code.** `make train` captures
  windows by running the *release service* in `--dump-windows` mode against
  the replay - the exact ingest/fusion/windowing path used live. There is no
  second featurization implementation to drift out of sync (the cheapest
  train/serve-skew insurance I know of).
- **Protobuf as the single contract.** One schema file, two code generators,
  length-delimited framing on disk, the same bytes over HTTP. The Python
  generated code is committed so a fresh clone works offline.
- **Embedded Python over a model-server.** For one scorer on one box, an RPC
  hop buys latency and a second failure domain, and buys nothing back. The
  PyO3 boundary is small enough to hold in your head, which is the point.
- **Mission-phase gating.** Spin-up and touchdown transients are expected
  one-off dynamics, not anomalies; replays (and therefore training,
  calibration and the demo) trim 30 s at both ends of the armed span, the
  moral equivalent of gating on flight phase in a real deployment.

## Data

Real flights from the PX4 Flight Review public database - one MicoAir H743
quadcopter flying the same automated routine three times (train x2, demo x1)
plus a different airframe used only as a drift check. `tools/get_data.sh`
pins SHA-256 checksums; `data/README.md` has links and provenance. A small
ULog from the pyulog test suite (BSD-3) is committed for offline smoke tests.

## Field notes

What actually broke while building this, in the order it hurt:

- **The first "training pair" was a trap.** Two 14-minute logs from the same
  racing quad looked ideal until cross-flight precision came out at 0.15.
  Feature attribution (mean |z| of flagged windows against training features)
  showed roll/yaw-rate spreads 6 sigma high - flight A barely moved
  (roll std 0.23 deg, a near-static bench session), flight B actually flew.
  No model fixes a training set like that; the fix was data curation:
  finding a vehicle with three comparable flights of one routine.
- **Three of those "comparable flights" were one file.** Identical sizes,
  identical SHA-256 - the same log uploaded three times to the public
  database. Deduplicate before celebrating a fleet.
- **Absolute-level features don't transfer.** Mean battery current and mean
  motor output drift with discharge state and flying style between flights of
  the *same* vehicle; late-flight windows all flagged. Dropping every
  absolute-level feature (keeping spreads, ranges, slope, band energy) fixed
  transfer without hurting recall - within-window level *changes* still show
  up in ranges and slopes.
- **The first window of every flight poisoned calibration.** Takeoff spin-up
  reconstructed at error 111 against a p99.9 of 0.74, and with small
  validation sets the max sets the threshold - one transient window made the
  autoencoder blind (threshold 33). Same story at the other end: the landing
  descent lives ~20-30 s before the armed span ends. Hence the 30 s
  mission-phase trim. Alarm thresholds are only as clean as the "clean" data.
- **IsolationForests dilute single-feature outliers.** Setting one feature to
  100 (training range 0.61-0.72) moved the score from 0.506 to 0.518 at 33
  dimensions. Faults that perturb correlated channel *sets* - which is what
  physical faults do, and what the injectors simulate - are what it actually
  catches. The unit test encodes that instead of a fragile single-channel
  expectation.
- **"Latency" was negative until the metric got honest.** Events start at the
  first flagged window's t_start, which reaches 6.4 s into the past; measured
  that way the monitor "detected" faults before they happened. Events now
  carry `alarm_t` - the t_end of the window that satisfied the persistence
  rule, i.e. the moment an operator could actually know (+3-8 s here).
- **A battery-sag *recovery* fired an alarm after the fault.** The voltage
  ramping back up is fault-caused signal riding one window past the labeled
  segment; the evaluation pads attribution asymmetrically (1 s before onset,
  window+stride after offset) instead of using a symmetric fudge factor.
- **Embedded interpreters know nothing about venvs.** PyO3 links the base
  CPython; site-packages and the ml package must be injected via sys.path
  (`--python-path`, computed by the orchestrators). Build-time counterpart:
  `PYO3_PYTHON` must point into the venv or you link a different Python than
  you run.
- **API churn beats every tutorial.** pyo3 0.29 renamed `with_gil` ->
  `Python::attach` and `downcast_into` -> `cast_into`; the mavlink crate
  moved dialects to `mavlink::dialects::*` behind granular features. Reading
  the resolved crate's source in `~/.cargo/registry` was faster than any doc.
- **macOS still ships GNU make 3.81**, whose direct-exec fast path resolves
  commands against its startup PATH and ignores an exported override -
  `cargo` ran fine on lines with env-var prefixes (shell path) and "didn't
  exist" on plain ones. Absolute `$(CARGO)` everywhere.
- Small ones: naming a script `inspect.py` shadows the stdlib and breaks
  numpy imports; loopback UDP survived 40x replay with zero drops but the
  skip counter still caught the scorer stalling (3 windows at 40x - the
  backpressure design paying rent); `time_boot_ms` carrying flight time
  rather than wall time is what makes the whole evaluation speed-independent.

## Limitations, and what I'd do next

- Two training flights is a floor, not a fleet. The honest fix for the
  max-margin fallback is simply more clean validation hours per platform
  (>= 2250 windows for the 2/h budget); the report computes the number.
- The injected faults are synthetic by necessity (public logs of real
  in-flight failures with ground truth are rare). The magnitudes are
  physically argued - a damaged prop is a high-single-digit vibration
  multiplier, not a percentage - but validating against a real fault dataset
  (e.g. CMU's ALFA) is the obvious next step.
- The mild battery sag (severity 0.35) is a deliberate near-threshold case;
  on the real pipeline it sits below the conservative thresholds. Detecting
  it at the same false-alarm budget needs either more validation data or a
  sag-specific feature (e.g. voltage-under-load residual against a battery
  model).
- Score decay/hysteresis on event *close* (currently 2 clean windows) and a
  proper flight-phase input (nav_state from the stream instead of a time
  trim) are both small, worthwhile hardening steps.
- Live SITL ingestion is documented in `docs/live-sitl.md` but not CI-tested
  here; the replay path is the supported demo.

## Repo layout

```
proto/          wire schema (single source of truth)
core/           Rust service: ingest, fuse, window, mailbox, events, API, PyO3
ml/             Python package: features, detectors, calibration, bridge, training
tools/          replay.py, capture.py, demo.py, get_data.sh
data/           flight logs (fetched; one small sample committed) + provenance
models/         trained artifacts, committed for out-of-the-box demos
docs/           live SITL notes
```

MIT license. Flight logs remain courtesy of their public uploaders (see
`data/README.md`).
