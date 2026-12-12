//! Twilight — a local-engines front desk for the SFW fleet.
//!
//! One Rust binary, three faces: an rmcp MCP server (modern era only),
//! a terminal UI over the same state, and a detached job runner. The
//! server detects, catalogs, and drives the local model engines on a
//! machine (rose is the default engine), and aligns two model-
//! modification tracks for the lumen-side animation/game pipelines:
//!
//! - the **fine-tune track** — frozen hashed dataset manifests, trainer
//!   adapters behind one job interface, gate hooks as first-class
//!   steps, and an artefact registry carrying the full provenance
//!   chain;
//! - the **abliteration track** — refusal-direction surgery that emits
//!   a new artefact with mandatory before/after measurement, never
//!   mutating the original.
//!
//! Both tracks sit behind the estate intake gate: GGUF artefacts are
//! scanned by gguf-radar before first use, the hard-excluded 2026-11
//! poisoned set is refused by name, and pickle-family artefacts refuse
//! until the estate model-gate lands.

#![forbid(unsafe_code)]

pub mod abliterate;
pub mod app;
pub mod census;
pub mod config;
pub mod errors;
pub mod frontdoor;
pub mod guard;
pub mod http;
pub mod intake;
pub mod jobs;
pub mod manifest;
pub mod probes;
pub mod proc;
pub mod registry;
pub mod safetensors;
pub mod server;
pub mod store;
pub mod time;
pub mod tui;

use std::path::PathBuf;

/// Shared application state for the server and the TUI.
#[derive(Debug)]
pub struct AppState {
    /// Parsed configuration.
    pub config: config::Config,
    /// The config file in use, when one was named or found; the job
    /// runner is spawned with the same file.
    pub config_path: Option<PathBuf>,
    /// Resolved state directory.
    pub state_dir: PathBuf,
}

impl AppState {
    /// Build state from an optional explicit config path.
    pub fn load(explicit: Option<&std::path::Path>) -> errors::TwResult<AppState> {
        let config = config::Config::load(explicit)?;
        let config_path = match explicit {
            Some(path) => Some(path.to_path_buf()),
            None => {
                let default = config::default_config_path();
                if default.exists() {
                    Some(default)
                } else {
                    None
                }
            }
        };
        let state_dir = config.state_dir();
        Ok(AppState {
            config,
            config_path,
            state_dir,
        })
    }
}
