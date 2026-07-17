//! Single-slot "latest value wins" mailbox.
//!
//! The scorer must never fall behind the stream: if Python is slower than the
//! window rate, queueing windows would only ever grow the lag (and the
//! memory). Instead the producer overwrites the slot and we count what was
//! skipped. The consumer always works on the freshest window - the right
//! trade for live monitoring over a constrained link, and the skip counter
//! makes the data loss observable instead of silent.

use std::sync::{Condvar, Mutex};

#[derive(Debug)]
struct Slot<T> {
    value: Option<T>,
    skipped: u64,
    closed: bool,
}

#[derive(Debug)]
pub struct Mailbox<T> {
    slot: Mutex<Slot<T>>,
    ready: Condvar,
}

impl<T> Default for Mailbox<T> {
    fn default() -> Self {
        Self::new()
    }
}

impl<T> Mailbox<T> {
    #[must_use]
    pub fn new() -> Self {
        Self {
            slot: Mutex::new(Slot {
                value: None,
                skipped: 0,
                closed: false,
            }),
            ready: Condvar::new(),
        }
    }

    /// Deposit a value, replacing (and counting) any unconsumed one.
    /// Returns `false` if the mailbox is closed.
    pub fn put(&self, value: T) -> bool {
        let mut slot = self.slot.lock().expect("mailbox poisoned");
        if slot.closed {
            return false;
        }
        if slot.value.replace(value).is_some() {
            slot.skipped += 1;
        }
        self.ready.notify_one();
        true
    }

    /// Block until a value is available or the mailbox is closed.
    /// Returns `None` only after `close()`.
    pub fn take(&self) -> Option<T> {
        let mut slot = self.slot.lock().expect("mailbox poisoned");
        loop {
            if let Some(v) = slot.value.take() {
                return Some(v);
            }
            if slot.closed {
                return None;
            }
            slot = self.ready.wait(slot).expect("mailbox poisoned");
        }
    }

    /// Number of values overwritten before they were consumed.
    pub fn skipped(&self) -> u64 {
        self.slot.lock().expect("mailbox poisoned").skipped
    }

    /// Wake the consumer and make it drain-then-exit.
    pub fn close(&self) {
        self.slot.lock().expect("mailbox poisoned").closed = true;
        self.ready.notify_all();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;
    use std::thread;
    use std::time::Duration;

    #[test]
    fn latest_value_wins_and_skips_are_counted() {
        let mb = Mailbox::new();
        assert!(mb.put(1));
        assert!(mb.put(2));
        assert!(mb.put(3));
        assert_eq!(mb.take(), Some(3));
        assert_eq!(mb.skipped(), 2);
    }

    #[test]
    fn take_blocks_until_put() {
        let mb = Arc::new(Mailbox::new());
        let producer = {
            let mb = Arc::clone(&mb);
            thread::spawn(move || {
                thread::sleep(Duration::from_millis(30));
                mb.put(42);
            })
        };
        assert_eq!(mb.take(), Some(42)); // would hang forever if broken
        producer.join().unwrap();
    }

    #[test]
    fn close_drains_remaining_value_then_yields_none() {
        let mb = Mailbox::new();
        mb.put(7);
        mb.close();
        assert!(!mb.put(8), "put after close must be rejected");
        assert_eq!(mb.take(), Some(7));
        assert_eq!(mb.take(), None);
    }
}
