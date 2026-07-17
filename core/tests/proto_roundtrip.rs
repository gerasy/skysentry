//! Wire-schema round-trips: what prost encodes, prost decodes - and the
//! length-delimited framing matches what the Python side reads.

use prost::Message;
use skysentry_core::pb;

fn sample_window(seq: u64) -> pb::Window {
    pb::Window {
        seq,
        t_start: 100.0 + seq as f64,
        t_end: 106.4 + seq as f64,
        rows: 4,
        cols: skysentry_core::NUM_CHANNELS as u32,
        values: (0..4 * skysentry_core::NUM_CHANNELS)
            .map(|i| i as f32 * 0.5)
            .collect(),
    }
}

#[test]
fn window_roundtrip_is_lossless() {
    let window = sample_window(7);
    let bytes = window.encode_to_vec();
    let decoded = pb::Window::decode(bytes.as_slice()).expect("decode");
    assert_eq!(window, decoded);
}

#[test]
fn event_log_roundtrip_with_nested_messages() {
    let log = pb::EventLog {
        status: Some(pb::Status {
            packets: 123,
            frames: 45,
            windows_scored: 6,
            last_frame_t: 99.5,
            ..Default::default()
        }),
        events: vec![pb::AnomalyEvent {
            id: 1,
            t_start: 10.0,
            t_end: 20.0,
            open: false,
            peak_if: 0.7,
            peak_ae: 3.5,
            windows: 5,
            alarm_t: 13.2,
        }],
        recent_scores: vec![pb::WindowScore {
            seq: 9,
            t_start: 1.0,
            t_end: 7.4,
            if_score: 0.4,
            ae_score: 0.2,
            flagged: false,
        }],
    };
    let decoded = pb::EventLog::decode(log.encode_to_vec().as_slice()).expect("decode");
    assert_eq!(log, decoded);
}

#[test]
fn length_delimited_stream_roundtrip() {
    // The dump-file format: concatenated varint-prefixed messages.
    let mut buf = Vec::new();
    for seq in 0..3 {
        sample_window(seq)
            .encode_length_delimited(&mut buf)
            .expect("encode");
    }
    let mut slice = bytes::Bytes::from(buf);
    for seq in 0..3 {
        let decoded = pb::Window::decode_length_delimited(&mut slice).expect("decode");
        assert_eq!(decoded, sample_window(seq));
    }
    assert!(slice.is_empty(), "no trailing bytes");
}

#[test]
fn channel_enum_matches_num_channels() {
    // Guards proto <-> Rust drift: the last channel must sit at index
    // NUM_CHANNELS - 1 and nothing may exist beyond it.
    assert_eq!(
        pb::Channel::MotorSpread as usize,
        skysentry_core::NUM_CHANNELS - 1
    );
    assert!(pb::Channel::try_from(skysentry_core::NUM_CHANNELS as i32).is_err());
}
