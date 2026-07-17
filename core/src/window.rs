//! Rolling window over fused frames with strictly bounded memory.

use crate::fuse::Frame;
use crate::{NUM_CHANNELS, pb};
use std::collections::VecDeque;

/// Maintains a ring of the last `rows` frames and emits a snapshot every
/// `stride` frames once the ring is full. Memory is bounded by construction:
/// the ring never holds more than `rows` frames, and each snapshot allocates
/// exactly one `rows * NUM_CHANNELS` vector.
#[derive(Debug)]
pub struct WindowBuilder {
    rows: usize,
    stride: usize,
    ring: VecDeque<Frame>,
    since_last: usize,
    seq: u64,
}

impl WindowBuilder {
    /// # Panics
    /// Panics if `rows` or `stride` is zero (configuration error).
    #[must_use]
    pub fn new(rows: usize, stride: usize) -> Self {
        assert!(rows > 0 && stride > 0, "rows and stride must be positive");
        Self {
            rows,
            stride,
            ring: VecDeque::with_capacity(rows),
            since_last: 0,
            seq: 0,
        }
    }

    /// Push one frame; returns a snapshot when the window is due.
    ///
    /// The first snapshot fires as soon as the ring first fills (earliest
    /// possible verdict), then every `stride` frames after that.
    pub fn push(&mut self, frame: Frame) -> Option<pb::Window> {
        if self.ring.len() == self.rows {
            self.ring.pop_front();
        }
        self.ring.push_back(frame);
        if self.ring.len() < self.rows {
            return None;
        }
        // Ring just filled for the first time (seq == 0), or stride elapsed.
        self.since_last += 1;
        if self.seq > 0 && self.since_last < self.stride {
            return None;
        }
        self.since_last = 0;
        Some(self.snapshot())
    }

    fn snapshot(&mut self) -> pb::Window {
        self.seq += 1;
        let mut values = Vec::with_capacity(self.rows * NUM_CHANNELS);
        for frame in &self.ring {
            values.extend_from_slice(&frame.values);
        }
        pb::Window {
            seq: self.seq,
            t_start: self.ring.front().map_or(0.0, |f| f.t),
            t_end: self.ring.back().map_or(0.0, |f| f.t),
            rows: u32::try_from(self.rows).unwrap_or(u32::MAX),
            cols: u32::try_from(NUM_CHANNELS).unwrap_or(u32::MAX),
            values,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn frame(i: usize) -> Frame {
        let mut values = [0.0_f32; NUM_CHANNELS];
        values[0] = i as f32; // roll column carries the frame index
        Frame {
            t: i as f64 * 0.1,
            values,
        }
    }

    #[test]
    fn first_snapshot_when_full_then_every_stride() {
        let mut wb = WindowBuilder::new(4, 2);
        let mut snaps = vec![];
        for i in 0..12 {
            if let Some(w) = wb.push(frame(i)) {
                snaps.push((i, w.seq));
            }
        }
        // Full at frame 3, then every 2 frames.
        assert_eq!(snaps, vec![(3, 1), (5, 2), (7, 3), (9, 4), (11, 5)]);
    }

    #[test]
    fn snapshot_is_ordered_and_contiguous_across_wraparound() {
        let mut wb = WindowBuilder::new(4, 3);
        let mut last = None;
        for i in 0..40 {
            if let Some(w) = wb.push(frame(i)) {
                last = Some(w);
            }
        }
        let w = last.expect("windows emitted");
        assert_eq!(w.rows, 4);
        assert_eq!(w.cols as usize, NUM_CHANNELS);
        // Last window must contain frames 36..=39 in order, oldest first.
        let rolls: Vec<f32> = (0..4).map(|r| w.values[r * NUM_CHANNELS]).collect();
        assert_eq!(rolls, vec![36.0, 37.0, 38.0, 39.0]);
        assert!((w.t_start - 3.6).abs() < 1e-9);
        assert!((w.t_end - 3.9).abs() < 1e-9);
    }

    #[test]
    fn ring_never_exceeds_capacity() {
        let mut wb = WindowBuilder::new(8, 4);
        for i in 0..1000 {
            wb.push(frame(i));
            assert!(wb.ring.len() <= 8);
        }
    }
}
