//! The PyO3 boundary, tested against the stdlib-only EchoScorer in
//! skysentry_ml.bridge: values marshalled Rust -> Python, tuple marshalled
//! back, exceptions surfaced as errors. No numpy/torch/models required -
//! only the ml package sources, located relative to this crate.

use skysentry_core::pb;
use skysentry_core::score::PyScorer;
use std::path::{Path, PathBuf};

fn ml_src() -> Vec<PathBuf> {
    vec![Path::new(env!("CARGO_MANIFEST_DIR")).join("../ml/src")]
}

fn window(values: Vec<f32>, rows: u32, cols: u32) -> pb::Window {
    pb::Window {
        seq: 42,
        t_start: 5.0,
        t_end: 11.4,
        rows,
        cols,
        values,
    }
}

#[test]
fn echo_scorer_marshalls_values_and_scores() {
    let scorer = PyScorer::new(Path::new(":echo:"), &ml_src()).expect("load echo scorer");
    let score = scorer
        .score(&window(vec![1.0, 2.0, 3.0, 4.0], 2, 2))
        .expect("score");
    // EchoScorer returns (mean, max, mean > 1.0).
    assert!((score.if_score - 2.5).abs() < 1e-12);
    assert!((score.ae_score - 4.0).abs() < 1e-12);
    assert!(score.flagged);
    // Window identity travels with the score.
    assert_eq!(score.seq, 42);
    assert!((score.t_start - 5.0).abs() < 1e-12);
    assert!((score.t_end - 11.4).abs() < 1e-12);
}

#[test]
fn python_exceptions_surface_as_errors_with_context() {
    let scorer = PyScorer::new(Path::new(":echo:"), &ml_src()).expect("load echo scorer");
    let err = scorer
        .score(&window(vec![1.0, 2.0, 3.0], 2, 2)) // 3 values, claims 2x2
        .expect_err("shape mismatch must fail");
    let msg = err.to_string();
    assert!(msg.contains("shape mismatch"), "unhelpful error: {msg}");
}

#[test]
fn missing_model_dir_fails_fast_with_hint() {
    let err = PyScorer::new(Path::new("/nonexistent/models"), &ml_src())
        .expect_err("missing model dir must fail");
    let msg = err.to_string();
    assert!(msg.contains("does not exist"), "unhelpful error: {msg}");
}
