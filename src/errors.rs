//! Typed domain errors with stable machine-readable codes.
//!
//! Protocol and parameter faults are JSON-RPC errors raised by the server
//! layer; everything in this module is a *domain* outcome and rides a
//! successful tool response as an `isError` payload carrying one of these
//! codes, so a refusal is never dressed up as a protocol fault or a fake
//! success.

use std::fmt;

/// A domain error: a stable code plus a bounded human-readable message.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TwError {
    /// Stable machine-readable code, e.g. `TW-GATED`.
    pub code: &'static str,
    /// Bounded context for the caller; never carries secrets or full paths
    /// beyond the artefact the caller itself named.
    pub message: String,
}

impl TwError {
    /// Build an error from a stable code and a message.
    pub fn new(code: &'static str, message: impl Into<String>) -> Self {
        Self {
            code,
            message: message.into(),
        }
    }

    /// A gated act refused because one of its gates is not satisfied.
    pub fn gated(message: impl Into<String>) -> Self {
        Self::new("TW-GATED", message)
    }

    /// An artefact failed the intake gate (scan, hard-exclude, or format).
    pub fn intake(message: impl Into<String>) -> Self {
        Self::new("TW-INTAKE", message)
    }

    /// A caller parameter failed validation.
    pub fn param(message: impl Into<String>) -> Self {
        Self::new("TW-PARAM", message)
    }

    /// The requested record or artefact does not exist.
    pub fn not_found(message: impl Into<String>) -> Self {
        Self::new("TW-NOT-FOUND", message)
    }

    /// An I/O or subprocess failure inside a tool's own execution.
    pub fn exec(message: impl Into<String>) -> Self {
        Self::new("TW-EXEC", message)
    }

    /// Render as the JSON body carried by an `isError` tool result.
    pub fn to_json(&self) -> serde_json::Value {
        serde_json::json!({
            "ok": false,
            "code": self.code,
            "error": self.message,
        })
    }
}

impl fmt::Display for TwError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}: {}", self.code, self.message)
    }
}

impl std::error::Error for TwError {}

impl From<std::io::Error> for TwError {
    fn from(err: std::io::Error) -> Self {
        Self::exec(err.to_string())
    }
}

/// Result alias for domain operations.
pub type TwResult<T> = Result<T, TwError>;
