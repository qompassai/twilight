//! Bounded subprocess execution.
//!
//! Every external command twilight runs (gguf-radar, trainer adapters,
//! gate hooks) goes through here: separate argv values, never a shell;
//! a hard deadline with the child killed on expiry; stdout drained to a
//! capped buffer; stderr kept as a bounded tail for the run record.

use std::path::Path;
use std::process::Stdio;
use std::time::Duration;

use tokio::io::AsyncReadExt;
use tokio::process::Command;

use crate::errors::{TwError, TwResult};

/// Default stdout capture cap in bytes (1 MiB).
pub const STDOUT_BYTES_MAX: usize = 1 << 20;
/// Stderr tail kept for records, in bytes.
pub const STDERR_TAIL_BYTES: usize = 8 * 1024;

/// The outcome of a bounded subprocess run.
#[derive(Debug, Clone)]
pub struct ProcOutcome {
    /// Exit code when the child exited on its own; `None` on signal/timeout.
    pub exit_code: Option<i32>,
    /// True when the deadline fired and the child was killed.
    pub timed_out: bool,
    /// Captured stdout, truncated at the cap (truncation is reported).
    pub stdout: Vec<u8>,
    /// Whether stdout hit the capture cap.
    pub stdout_truncated: bool,
    /// The last bytes of stderr, for the record.
    pub stderr_tail: String,
}

/// Run `argv` to completion under a deadline.
///
/// # Errors
/// Returns `TW-EXEC` when the command cannot be spawned. A non-zero exit
/// is an outcome, not an error — callers gate on it.
pub async fn run_bounded(
    argv: &[String],
    cwd: Option<&Path>,
    timeout: Duration,
) -> TwResult<ProcOutcome> {
    if argv.is_empty() {
        return Err(TwError::exec("empty argv"));
    }
    let mut command = Command::new(&argv[0]);
    command
        .args(&argv[1..])
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .kill_on_drop(true);
    if let Some(dir) = cwd {
        command.current_dir(dir);
    }
    let mut child = command
        .spawn()
        .map_err(|err| TwError::exec(format!("spawn {}: {err}", argv[0])))?;
    let mut out_pipe = child.stdout.take().expect("stdout piped");
    let mut err_pipe = child.stderr.take().expect("stderr piped");
    let drain_out = async {
        let mut buf = Vec::new();
        let mut chunk = [0u8; 16 * 1024];
        let mut truncated = false;
        loop {
            match out_pipe.read(&mut chunk).await {
                Ok(0) | Err(_) => break,
                Ok(read) => {
                    if buf.len() < STDOUT_BYTES_MAX {
                        let take = (STDOUT_BYTES_MAX - buf.len()).min(read);
                        buf.extend_from_slice(&chunk[..take]);
                        if take < read {
                            truncated = true;
                        }
                    } else {
                        truncated = true;
                    }
                }
            }
        }
        (buf, truncated)
    };
    let drain_err = async {
        let mut tail: Vec<u8> = Vec::new();
        let mut chunk = [0u8; 16 * 1024];
        loop {
            match err_pipe.read(&mut chunk).await {
                Ok(0) | Err(_) => break,
                Ok(read) => {
                    tail.extend_from_slice(&chunk[..read]);
                    if tail.len() > STDERR_TAIL_BYTES {
                        let drop = tail.len() - STDERR_TAIL_BYTES;
                        tail.drain(..drop);
                    }
                }
            }
        }
        String::from_utf8_lossy(&tail).into_owned()
    };
    let joined = async { tokio::join!(child.wait(), drain_out, drain_err) };
    match tokio::time::timeout(timeout, joined).await {
        Ok((status, (stdout, truncated), stderr_tail)) => {
            let status = status.map_err(|err| TwError::exec(format!("wait: {err}")))?;
            Ok(ProcOutcome {
                exit_code: status.code(),
                timed_out: false,
                stdout,
                stdout_truncated: truncated,
                stderr_tail,
            })
        }
        Err(_) => Ok(ProcOutcome {
            exit_code: None,
            timed_out: true,
            stdout: Vec::new(),
            stdout_truncated: false,
            stderr_tail: String::new(),
        }),
    }
}
