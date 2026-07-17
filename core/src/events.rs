//! Turn per-window flags into anomaly events with a persistence rule.
//!
//! A single flagged window is not an alarm. Events open after `k` consecutive
//! flagged windows and close after `m` consecutive clean ones - standard
//! alarm hysteresis: it suppresses single-window flicker at the cost of one
//! stride of extra latency. The event-level false-alarm rate this yields is
//! validated empirically during calibration (see ml/ docs), not derived from
//! an independence assumption that overlapping windows would violate anyway.

use crate::pb;
use std::collections::VecDeque;

/// State transition reported to the caller for logging.
#[derive(Debug, Clone, PartialEq)]
pub enum Transition {
    Opened(pb::AnomalyEvent),
    Closed(pb::AnomalyEvent),
}

#[derive(Debug)]
pub struct EventTracker {
    open_after: u32,
    close_after: u32,
    max_events: usize,
    max_scores: usize,
    consecutive_flagged: u32,
    consecutive_clean: u32,
    current: Option<pb::AnomalyEvent>,
    /// Windows since the event's first flagged window, kept while opening.
    pending: Vec<pb::WindowScore>,
    events: VecDeque<pb::AnomalyEvent>,
    scores: VecDeque<pb::WindowScore>,
    next_id: u64,
    total: u64,
}

impl EventTracker {
    #[must_use]
    pub fn new(open_after: u32, close_after: u32, max_events: usize, max_scores: usize) -> Self {
        assert!(open_after >= 1 && close_after >= 1);
        Self {
            open_after,
            close_after,
            max_events,
            max_scores,
            consecutive_flagged: 0,
            consecutive_clean: 0,
            current: None,
            pending: Vec::new(),
            events: VecDeque::new(),
            scores: VecDeque::new(),
            next_id: 1,
            total: 0,
        }
    }

    /// Feed one scored window; returns a transition when an event opens or
    /// closes.
    pub fn observe(&mut self, score: pb::WindowScore) -> Option<Transition> {
        self.push_score(score);
        if score.flagged {
            self.consecutive_clean = 0;
            self.consecutive_flagged += 1;
            match &mut self.current {
                Some(event) => {
                    Self::absorb(event, &score);
                    None
                }
                None => {
                    self.pending.push(score);
                    (self.consecutive_flagged >= self.open_after).then(|| self.open())
                }
            }
        } else {
            self.consecutive_flagged = 0;
            self.pending.clear();
            if self.current.is_some() {
                self.consecutive_clean += 1;
                if self.consecutive_clean >= self.close_after {
                    return Some(self.close());
                }
            }
            None
        }
    }

    fn open(&mut self) -> Transition {
        let first = &self.pending[0];
        let trigger = self.pending.last().expect("pending is non-empty");
        let mut event = pb::AnomalyEvent {
            id: self.next_id,
            t_start: first.t_start,
            t_end: first.t_end,
            open: true,
            peak_if: 0.0,
            peak_ae: 0.0,
            windows: 0,
            // The alarm exists only once the k-th consecutive window is
            // scored; that window's t_end is when an operator could know.
            alarm_t: trigger.t_end,
        };
        self.next_id += 1;
        self.total += 1;
        for s in std::mem::take(&mut self.pending) {
            Self::absorb(&mut event, &s);
        }
        self.current = Some(event);
        Transition::Opened(event)
    }

    fn close(&mut self) -> Transition {
        let mut event = self.current.take().expect("close() requires an open event");
        event.open = false;
        self.consecutive_clean = 0;
        if self.events.len() == self.max_events {
            self.events.pop_front();
        }
        self.events.push_back(event);
        Transition::Closed(event)
    }

    fn absorb(event: &mut pb::AnomalyEvent, s: &pb::WindowScore) {
        event.t_end = s.t_end;
        event.peak_if = event.peak_if.max(s.if_score);
        event.peak_ae = event.peak_ae.max(s.ae_score);
        event.windows += 1;
    }

    fn push_score(&mut self, s: pb::WindowScore) {
        if self.scores.len() == self.max_scores {
            self.scores.pop_front();
        }
        self.scores.push_back(s);
    }

    #[must_use]
    pub fn events_total(&self) -> u64 {
        self.total
    }

    #[must_use]
    pub fn open_event(&self) -> Option<&pb::AnomalyEvent> {
        self.current.as_ref()
    }

    /// Closed events plus the currently open one (if any), oldest first.
    #[must_use]
    pub fn all_events(&self) -> Vec<pb::AnomalyEvent> {
        let mut out: Vec<_> = self.events.iter().cloned().collect();
        if let Some(e) = &self.current {
            out.push(*e);
        }
        out
    }

    #[must_use]
    pub fn recent_scores(&self) -> Vec<pb::WindowScore> {
        self.scores.iter().cloned().collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn score(seq: u64, flagged: bool) -> pb::WindowScore {
        pb::WindowScore {
            seq,
            t_start: seq as f64,
            t_end: seq as f64 + 6.4,
            if_score: if flagged { 0.9 } else { 0.1 },
            ae_score: 0.2,
            flagged,
        }
    }

    fn run(tracker: &mut EventTracker, flags: &[bool]) -> Vec<&'static str> {
        flags
            .iter()
            .enumerate()
            .filter_map(|(i, &f)| tracker.observe(score(i as u64, f)))
            .map(|t| match t {
                Transition::Opened(_) => "open",
                Transition::Closed(_) => "close",
            })
            .collect()
    }

    #[test]
    fn single_flag_does_not_open() {
        let mut t = EventTracker::new(2, 2, 16, 16);
        assert!(run(&mut t, &[false, true, false, true, false]).is_empty());
        assert_eq!(t.events_total(), 0);
    }

    #[test]
    fn opens_after_k_and_closes_after_m() {
        let mut t = EventTracker::new(2, 2, 16, 16);
        let transitions = run(&mut t, &[false, true, true, true, false, false, false]);
        assert_eq!(transitions, vec!["open", "close"]);
        let events = t.all_events();
        assert_eq!(events.len(), 1);
        let e = &events[0];
        assert!(!e.open);
        assert_eq!(e.windows, 3);
        // Event start is the *first* flagged window, not the k-th.
        assert!((e.t_start - 1.0).abs() < 1e-9);
        assert!((e.t_end - (3.0 + 6.4)).abs() < 1e-9);
        assert!((e.peak_if - 0.9).abs() < 1e-9);
        // ... but the alarm time is the k-th window's t_end (k = 2 here).
        assert!((e.alarm_t - (2.0 + 6.4)).abs() < 1e-9);
    }

    #[test]
    fn open_event_is_visible_and_rings_are_bounded() {
        let mut t = EventTracker::new(1, 1, 2, 4);
        // Three separate events with max_events = 2: oldest must be dropped.
        run(&mut t, &[true, false, true, false, true]);
        assert!(t.open_event().is_some(), "last event still open");
        assert_eq!(t.all_events().len(), 3); // 2 closed (bounded) + 1 open
        assert_eq!(t.events_total(), 3);
        assert_eq!(t.recent_scores().len(), 4); // bounded by max_scores
    }
}
