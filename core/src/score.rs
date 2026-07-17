//! The PyO3 boundary: score windows with the embedded Python interpreter.
//!
//! Design notes:
//!
//! - Python is *embedded* (this process links libpython) rather than run as a
//!   sidecar with RPC. One process means one thing to deploy, no serialization
//!   hop and no half-alive states on a flaky box. The costs are honest too:
//!   the GIL serializes scoring (fine - one scorer thread by design) and the
//!   service now has Python in its address space.
//! - The boundary is kept deliberately narrow and typed: one `load_scorer()`
//!   call at startup, then `score(values, rows, cols) -> (if, ae, flagged)`
//!   per window. Plain lists and tuples cross the boundary - at 15 channels
//!   x 64 rows every 1.6 s the copy cost is irrelevant, and the contract is
//!   trivial to test from both sides.
//! - All Python work happens on the single scorer thread. `Python::attach`
//!   acquires the GIL for each call and releases it in between.

use crate::pb;
use pyo3::prelude::*;
use pyo3::types::{PyAnyMethods, PyListMethods};
use std::fmt;
use std::path::{Path, PathBuf};

#[derive(Debug)]
pub struct ScoreError(String);

impl fmt::Display for ScoreError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "python scorer: {}", self.0)
    }
}

impl std::error::Error for ScoreError {}

impl ScoreError {
    fn from_py(py: Python<'_>, err: &PyErr) -> Self {
        // Include the traceback: "exception in bridge.py" without a line
        // number is not actionable when it fires mid-flight.
        let tb = err
            .traceback(py)
            .and_then(|t| t.format().ok())
            .unwrap_or_default();
        Self(format!("{err}\n{tb}"))
    }
}

#[derive(Debug)]
pub struct PyScorer {
    scorer: Py<PyAny>,
}

impl PyScorer {
    /// Initialize the interpreter, extend `sys.path`, import
    /// `skysentry_ml.bridge` and load models from `model_dir`.
    ///
    /// `extra_paths` must contain the ml package source dir and the venv
    /// site-packages: an embedded interpreter starts with the base prefix's
    /// `sys.path` and knows nothing about virtualenvs.
    pub fn new(model_dir: &Path, extra_paths: &[PathBuf]) -> Result<Self, ScoreError> {
        Python::initialize();
        Python::attach(|py| {
            let sys_path = py
                .import("sys")
                .and_then(|sys| sys.getattr("path"))
                .map_err(|e| ScoreError::from_py(py, &e))?;
            let sys_path = sys_path
                .cast_into::<pyo3::types::PyList>()
                .map_err(|e| ScoreError(e.to_string()))?;
            for p in extra_paths {
                sys_path
                    .append(p.as_os_str())
                    .map_err(|e| ScoreError::from_py(py, &e))?;
            }
            let bridge = py
                .import("skysentry_ml.bridge")
                .map_err(|e| ScoreError::from_py(py, &e))?;
            let scorer = bridge
                .call_method1("load_scorer", (model_dir.as_os_str(),))
                .map_err(|e| ScoreError::from_py(py, &e))?;
            Ok(Self {
                scorer: scorer.unbind(),
            })
        })
    }

    /// Score one window. Returns the scores paired with the window's
    /// identity so downstream consumers never mix them up.
    pub fn score(&self, window: &pb::Window) -> Result<pb::WindowScore, ScoreError> {
        let (if_score, ae_score, flagged) = Python::attach(|py| {
            self.scorer
                .bind(py)
                .call_method1("score", (&window.values, window.rows, window.cols))
                .and_then(|r| r.extract::<(f64, f64, bool)>())
                .map_err(|e| ScoreError::from_py(py, &e))
        })?;
        Ok(pb::WindowScore {
            seq: window.seq,
            t_start: window.t_start,
            t_end: window.t_end,
            if_score,
            ae_score,
            flagged,
        })
    }
}
