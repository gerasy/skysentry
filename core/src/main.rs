//! skysentry-core binary: wire the ingest, scorer and API threads together.

use clap::Parser;
use mavlink::MavConnection;
use mavlink::dialects::common::MavMessage;
use prost::Message;
use skysentry_core::api::{self, AppState};
use skysentry_core::events::{EventTracker, Transition};
use skysentry_core::fuse::FrameFuser;
use skysentry_core::mailbox::Mailbox;
use skysentry_core::metrics::Counters;
use skysentry_core::pb;
use skysentry_core::score::PyScorer;
use skysentry_core::window::WindowBuilder;
use std::io::Write;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use tracing::{debug, error, info, warn};

#[derive(Parser, Debug)]
#[command(version, about = "MAVLink telemetry ingest + windowed anomaly scoring")]
struct Args {
    /// UDP address to listen on for MAVLink telemetry.
    #[arg(long, default_value = "127.0.0.1:14550")]
    listen: String,

    /// HTTP API bind address.
    #[arg(long, default_value = "127.0.0.1:8080")]
    http: String,

    /// Directory with trained model artifacts (see `make train`).
    #[arg(long, default_value = "models")]
    model_dir: PathBuf,

    /// Extra sys.path entries for the embedded interpreter: the ml package
    /// source dir and the venv site-packages. Repeatable.
    #[arg(long = "python-path")]
    python_paths: Vec<PathBuf>,

    /// Append every completed window to this file as varint length-delimited
    /// protobuf `Window` records (training capture).
    #[arg(long)]
    dump_windows: Option<PathBuf>,

    /// Skip scoring entirely (capture mode: no models required).
    #[arg(long)]
    no_score: bool,

    /// Frames per window.
    #[arg(long, default_value_t = 64)]
    rows: usize,

    /// Frames between window snapshots.
    #[arg(long, default_value_t = 16)]
    stride: usize,

    /// Consecutive flagged windows required to open an event.
    #[arg(long, default_value_t = 2)]
    open_after: u32,

    /// Consecutive clean windows required to close an event.
    #[arg(long, default_value_t = 2)]
    close_after: u32,
}

fn main() -> std::process::ExitCode {
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env().unwrap_or_else(|_| "info".into()),
        )
        .init();
    let args = Args::parse();

    let counters = Arc::new(Counters::default());
    let tracker = Arc::new(Mutex::new(EventTracker::new(
        args.open_after,
        args.close_after,
        1024,
        256,
    )));
    let mailbox = Arc::new(Mailbox::<pb::Window>::new());
    let state = Arc::new(AppState {
        counters: Arc::clone(&counters),
        tracker: Arc::clone(&tracker),
        mailbox: Arc::clone(&mailbox),
        ready: AtomicBool::new(args.no_score),
    });

    if !args.no_score {
        spawn_scorer(&args, &state);
    }
    spawn_ingest(&args, &state);

    let runtime = match tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
    {
        Ok(rt) => rt,
        Err(e) => {
            error!("tokio runtime: {e}");
            return std::process::ExitCode::FAILURE;
        }
    };
    if let Err(e) = runtime.block_on(serve_http(&args.http, Arc::clone(&state))) {
        error!("http server: {e}");
        return std::process::ExitCode::FAILURE;
    }

    // Graceful-ish shutdown: stop feeding the scorer, log the final tally and
    // let the process reap the ingest thread (it blocks in recv() by design;
    // there is no state to flush - the dump file is flushed per window).
    mailbox.close();
    let s = state.status();
    info!(
        "shutdown: packets={} frames={} scored={} skipped={} events={} score_errors={}",
        s.packets, s.frames, s.windows_scored, s.windows_skipped, s.events_total, s.score_errors
    );
    std::process::ExitCode::SUCCESS
}

/// Scorer thread: load models via PyO3, then drain the latest-window mailbox.
fn spawn_scorer(args: &Args, state: &Arc<AppState>) {
    let model_dir = args.model_dir.clone();
    let python_paths = args.python_paths.clone();
    let state = Arc::clone(state);
    thread::Builder::new()
        .name("scorer".into())
        .spawn(move || {
            let started = std::time::Instant::now();
            let scorer = match PyScorer::new(&model_dir, &python_paths) {
                Ok(s) => s,
                Err(e) => {
                    // Fail fast and loud: a monitoring service without its
                    // model is worse than a dead one (silent no-coverage).
                    error!("failed to initialize scorer: {e}");
                    std::process::exit(1);
                }
            };
            // Warm up on a zero window: the first real inference otherwise
            // pays for lazy torch/sklearn allocations mid-flight.
            let rows = 64_u32;
            let warmup = pb::Window {
                rows,
                cols: skysentry_core::NUM_CHANNELS as u32,
                values: vec![0.0; rows as usize * skysentry_core::NUM_CHANNELS],
                ..Default::default()
            };
            if let Err(e) = scorer.score(&warmup) {
                error!("scorer warmup failed: {e}");
                std::process::exit(1);
            }
            info!(
                "scorer ready in {:.2}s (models: {})",
                started.elapsed().as_secs_f64(),
                model_dir.display()
            );
            state.ready.store(true, Ordering::Relaxed);

            while let Some(window) = state.mailbox.take() {
                match scorer.score(&window) {
                    Ok(score) => {
                        Counters::bump(&state.counters.windows_scored);
                        debug!(
                            "window seq={} t=[{:.1},{:.1}] if={:.4} ae={:.4} flagged={}",
                            score.seq,
                            score.t_start,
                            score.t_end,
                            score.if_score,
                            score.ae_score,
                            score.flagged
                        );
                        let transition = {
                            let mut tracker = state.tracker.lock().expect("tracker poisoned");
                            tracker.observe(score)
                        };
                        match transition {
                            Some(Transition::Opened(e)) => warn!(
                                "ANOMALY OPEN  id={} t={:.1}s if={:.4} ae={:.4}",
                                e.id, e.t_start, e.peak_if, e.peak_ae
                            ),
                            Some(Transition::Closed(e)) => info!(
                                "anomaly CLOSE id={} t=[{:.1},{:.1}]s windows={} peak_if={:.4} peak_ae={:.4}",
                                e.id, e.t_start, e.t_end, e.windows, e.peak_if, e.peak_ae
                            ),
                            None => {}
                        }
                    }
                    Err(e) => {
                        Counters::bump(&state.counters.score_errors);
                        error!("score failed for window seq={}: {e}", window.seq);
                    }
                }
            }
            info!("scorer drained, exiting");
        })
        .expect("spawn scorer thread");
}

/// Ingest thread: blocking MAVLink recv loop -> fuse -> window -> dump/mailbox.
fn spawn_ingest(args: &Args, state: &Arc<AppState>) {
    let listen = args.listen.clone();
    let rows = args.rows;
    let stride = args.stride;
    let dump_path = args.dump_windows.clone();
    let no_score = args.no_score;
    let state = Arc::clone(state);
    thread::Builder::new()
        .name("ingest".into())
        .spawn(move || {
            let conn = match mavlink::connect::<MavMessage>(&format!("udpin:{listen}")) {
                Ok(c) => c,
                Err(e) => {
                    error!("cannot listen on udp {listen}: {e}");
                    std::process::exit(1);
                }
            };
            info!("listening for MAVLink on udp://{listen} (window={rows}, stride={stride})");
            let mut dump = dump_path.map(|p| {
                let file = std::fs::File::create(&p)
                    .unwrap_or_else(|e| panic!("cannot create dump file {}: {e}", p.display()));
                info!("dumping windows to {}", p.display());
                std::io::BufWriter::new(file)
            });
            let mut fuser = FrameFuser::new();
            let mut builder = WindowBuilder::new(rows, stride);
            loop {
                match conn.recv() {
                    Ok((_header, msg)) => {
                        Counters::bump(&state.counters.packets);
                        let Some(frame) = fuser.handle(&msg) else {
                            continue;
                        };
                        Counters::bump(&state.counters.frames);
                        state.counters.set_last_frame_t(frame.t);
                        let Some(window) = builder.push(frame) else {
                            continue;
                        };
                        if let Some(w) = dump.as_mut() {
                            let buf = window.encode_length_delimited_to_vec();
                            w.write_all(&buf)
                                .and_then(|()| w.flush())
                                .unwrap_or_else(|e| panic!("write to dump file failed: {e}"));
                        }
                        if !no_score {
                            state.mailbox.put(window);
                        }
                    }
                    Err(e) => {
                        Counters::bump(&state.counters.parse_errors);
                        debug!("mavlink recv error: {e}");
                    }
                }
            }
        })
        .expect("spawn ingest thread");
}

async fn serve_http(addr: &str, state: Arc<AppState>) -> std::io::Result<()> {
    let listener = tokio::net::TcpListener::bind(addr).await?;
    info!("http api on http://{addr} (GET /healthz, /api/v1/status, /api/v1/events)");
    axum::serve(listener, api::router(state))
        .with_graceful_shutdown(shutdown_signal())
        .await
}

async fn shutdown_signal() {
    use tokio::signal::unix::{SignalKind, signal};
    let mut term = signal(SignalKind::terminate()).expect("install SIGTERM handler");
    let mut int = signal(SignalKind::interrupt()).expect("install SIGINT handler");
    tokio::select! {
        _ = term.recv() => {}
        _ = int.recv() => {}
    }
    info!("shutdown signal received");
}
