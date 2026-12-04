//! On-disk record storage under the state directory.
//!
//! Layout: `manifests/`, `artefacts/`, `jobs/`, `outputs/`. Records are
//! JSON files named by their content hash or id. Writes are atomic
//! (temp file + rename in the same directory) so a killed runner never
//! leaves a half-written record behind; reads fail closed on malformed
//! JSON.

use std::path::{Path, PathBuf};

use serde::Serialize;
use serde::de::DeserializeOwned;

use crate::errors::{TwError, TwResult};

/// Subdirectories of the state dir, created on demand.
pub const SUBDIRS: &[&str] = &["manifests", "artefacts", "jobs", "outputs"];

/// Create the state layout if missing.
pub fn ensure_layout(state_dir: &Path) -> TwResult<()> {
    for subdir in SUBDIRS {
        std::fs::create_dir_all(state_dir.join(subdir))?;
    }
    Ok(())
}

/// Write a JSON record atomically: temp file in the same directory, then
/// rename over the target.
pub fn write_json_atomic<T: Serialize>(path: &Path, value: &T) -> TwResult<()> {
    let text = serde_json::to_string_pretty(value)
        .map_err(|err| TwError::exec(format!("serialize: {err}")))?;
    let temp = path.with_extension("json.tmp");
    std::fs::write(&temp, text)?;
    std::fs::rename(&temp, path)?;
    Ok(())
}

/// Read and parse a JSON record. Missing or malformed is an error.
pub fn read_json<T: DeserializeOwned>(path: &Path) -> TwResult<T> {
    let text = std::fs::read_to_string(path).map_err(|err| {
        if err.kind() == std::io::ErrorKind::NotFound {
            TwError::not_found(format!("record not found: {}", path.display()))
        } else {
            TwError::exec(format!("read {}: {err}", path.display()))
        }
    })?;
    serde_json::from_str(&text)
        .map_err(|err| TwError::exec(format!("record {} is malformed: {err}", path.display())))
}

/// List record file stems in a subdirectory, sorted, bounded.
pub fn list_record_ids(dir: &Path, limit: usize) -> Vec<String> {
    let mut ids = Vec::new();
    if let Ok(entries) = std::fs::read_dir(dir) {
        for entry in entries.flatten() {
            let path = entry.path();
            if path.extension().and_then(|ext| ext.to_str()) == Some("json")
                && let Some(stem) = path.file_stem().and_then(|stem| stem.to_str())
            {
                ids.push(stem.to_owned());
            }
        }
    }
    ids.sort();
    ids.truncate(limit);
    ids
}

/// Path of a record file inside a state subdirectory.
pub fn record_path(state_dir: &Path, subdir: &str, id: &str) -> PathBuf {
    state_dir.join(subdir).join(format!("{id}.json"))
}

/// Validate a caller-supplied record id before it becomes a path:
/// hex/hash-shaped or job-shaped tokens only, no separators, no dots —
/// an id is a name, never a path.
pub fn validate_id(id: &str) -> TwResult<()> {
    let ok = !id.is_empty()
        && id.len() <= 128
        && id
            .chars()
            .all(|ch| ch.is_ascii_alphanumeric() || ch == '-' || ch == '_');
    if ok {
        Ok(())
    } else {
        Err(TwError::param(format!("invalid record id: {id:?}")))
    }
}
