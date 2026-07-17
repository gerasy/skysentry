//! Minimal HTTP API carrying protobuf bodies (Twirp-style).
//!
//! Full gRPC (tonic) would buy streaming and codegen'd clients, but for a
//! single edge service a plain HTTP GET returning `application/x-protobuf`
//! keeps the wire debuggable with curl + `protoc --decode` and the dependency
//! tree small. The schema stays authoritative either way - it's the same
//! .proto both sides compile.

use crate::events::EventTracker;
use crate::mailbox::Mailbox;
use crate::metrics::Counters;
use crate::pb;
use axum::Router;
use axum::extract::State;
use axum::http::{StatusCode, header};
use axum::response::{IntoResponse, Response};
use axum::routing::get;
use prost::Message;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

pub struct AppState {
    pub counters: Arc<Counters>,
    pub tracker: Arc<Mutex<EventTracker>>,
    pub mailbox: Arc<Mailbox<pb::Window>>,
    /// False until the scorer finished loading models and warming up;
    /// /healthz reports 503 so orchestration can wait before streaming.
    pub ready: AtomicBool,
}

impl AppState {
    #[must_use]
    pub fn status(&self) -> pb::Status {
        let tracker = self.tracker.lock().expect("tracker poisoned");
        self.counters.snapshot(
            self.mailbox.skipped(),
            tracker.events_total(),
            u64::from(tracker.open_event().is_some()),
        )
    }

    #[must_use]
    pub fn event_log(&self) -> pb::EventLog {
        let (events, recent_scores) = {
            let tracker = self.tracker.lock().expect("tracker poisoned");
            (tracker.all_events(), tracker.recent_scores())
        };
        pb::EventLog {
            status: Some(self.status()),
            events,
            recent_scores,
        }
    }
}

fn proto_response(msg: &impl Message) -> Response {
    (
        StatusCode::OK,
        [(header::CONTENT_TYPE, "application/x-protobuf")],
        msg.encode_to_vec(),
    )
        .into_response()
}

async fn healthz(State(state): State<Arc<AppState>>) -> Response {
    if state.ready.load(Ordering::Relaxed) {
        (StatusCode::OK, "ok\n").into_response()
    } else {
        (StatusCode::SERVICE_UNAVAILABLE, "starting\n").into_response()
    }
}

async fn status(State(state): State<Arc<AppState>>) -> Response {
    proto_response(&state.status())
}

async fn events(State(state): State<Arc<AppState>>) -> Response {
    proto_response(&state.event_log())
}

pub fn router(state: Arc<AppState>) -> Router {
    Router::new()
        .route("/healthz", get(healthz))
        .route("/api/v1/status", get(status))
        .route("/api/v1/events", get(events))
        .with_state(state)
}
