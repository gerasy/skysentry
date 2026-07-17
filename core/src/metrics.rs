//! Lock-free service counters, snapshotted into the protobuf `Status`.

use crate::pb;
use std::sync::atomic::{AtomicU64, Ordering};

#[derive(Debug, Default)]
pub struct Counters {
    pub packets: AtomicU64,
    pub parse_errors: AtomicU64,
    pub frames: AtomicU64,
    pub windows_scored: AtomicU64,
    pub score_errors: AtomicU64,
    /// f64 bits of the most recent frame's flight time.
    last_frame_t: AtomicU64,
}

impl Counters {
    pub fn bump(counter: &AtomicU64) {
        counter.fetch_add(1, Ordering::Relaxed);
    }

    pub fn set_last_frame_t(&self, t: f64) {
        self.last_frame_t.store(t.to_bits(), Ordering::Relaxed);
    }

    #[must_use]
    pub fn last_frame_t(&self) -> f64 {
        f64::from_bits(self.last_frame_t.load(Ordering::Relaxed))
    }

    #[must_use]
    pub fn snapshot(
        &self,
        windows_skipped: u64,
        events_total: u64,
        events_open: u64,
    ) -> pb::Status {
        pb::Status {
            packets: self.packets.load(Ordering::Relaxed),
            parse_errors: self.parse_errors.load(Ordering::Relaxed),
            frames: self.frames.load(Ordering::Relaxed),
            windows_scored: self.windows_scored.load(Ordering::Relaxed),
            windows_skipped,
            events_total,
            events_open,
            last_frame_t: self.last_frame_t(),
            score_errors: self.score_errors.load(Ordering::Relaxed),
        }
    }
}
