//! The intake gate: no artefact is loaded, trained on, or operated on
//! until it has passed here.
//!
//! Estate law, implemented for twilight:
//! - Every GGUF is scanned by the pinned gguf-radar before first use.
//!   Exit 0 passes; 2 blocks; 1 (unreadable) blocks — unreadable is
//!   fail-closed, never a pass. A missing radar refuses GGUF intake.
//! - The five poisoned 2026-11 repositories and their Ollama mirror are
//!   hard-excluded by name pattern (the estate census tool's enforcement
//!   shape), regardless of any scan result. Matching is by path
//!   component, case-insensitive; the files themselves are never loaded
//!   to make this judgement.
//! - Non-GGUF artefacts get hash + format validation. Pickle-family
//!   files are a code-carrying class and refuse by default; the estate
//!   model-gate that will scan them is still landing, and this module
//!   names that gap rather than papering over it.

use std::path::{Path, PathBuf};
use std::time::Duration;

use serde::Serialize;
use sha2::{Digest, Sha256};

use crate::config::Config;
use crate::errors::{TwError, TwResult};
use crate::proc::run_bounded;
use crate::safetensors::SafeTensorsFile;

/// Name patterns for the hard-excluded 2026-11 poisoned set: the five
/// Hugging Face repositories (Mir2k ×2, timdedid ×3) and the timdedid
/// Ollama mirror, per the intake-gate record of 2026-11-29/30.
pub const HARD_EXCLUDED_PATTERNS: &[&str] = &[
    "mir2k",
    "timdedid",
    "inkling",
    "huihui",
    "qwen3-1.7b-cyber",
    "qwen3.8-cyber",
    "qwen3-cyber",
    "cyber-uncensored",
];

/// Directory census bound, mirroring the fleet census cap.
pub const CENSUS_ENTRIES_MAX: usize = 512;
/// Shards validated inside one directory artefact.
pub const DIR_SHARDS_MAX: usize = 64;

/// Artefact format classes the gate distinguishes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum ArtefactKind {
    /// A `.gguf` file (magic-checked).
    Gguf,
    /// A `.safetensors` file (header-validated).
    Safetensors,
    /// Pickle-family checkpoint (`.pt`, `.pth`, `.ckpt`, pickle magic).
    Pickle,
    /// An `.onnx` file.
    Onnx,
    /// A directory artefact (e.g. an HF model dir with shards).
    Directory,
    /// Anything else.
    Other,
}

/// What the gate concluded about one artefact.
#[derive(Debug, Clone, Serialize)]
pub struct IntakeReport {
    /// Path as the caller named it.
    pub path: String,
    /// Format class.
    pub kind: ArtefactKind,
    /// File size in bytes (sum of shards for a directory).
    pub bytes: u64,
    /// sha256 of the file (or of the sorted shard hashes for a
    /// directory); `None` in census mode, where nothing is hashed.
    pub sha256: Option<String>,
    /// One of `cleared`, `hard-excluded`, `blocked`, `unscanned`,
    /// `not-a-gguf`.
    pub intake_state: String,
    /// The measured detail behind the state (scanner verdict, format
    /// finding, or the reason for a refusal).
    pub detail: String,
}

/// Classify a path by extension and magic bytes. Never loads a model.
pub fn kind_of(path: &Path) -> ArtefactKind {
    if path.is_dir() {
        return ArtefactKind::Directory;
    }
    let extension = path
        .extension()
        .and_then(|ext| ext.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    match extension.as_str() {
        "gguf" => return ArtefactKind::Gguf,
        "safetensors" => return ArtefactKind::Safetensors,
        "pt" | "pth" | "ckpt" | "pickle" | "pkl" => return ArtefactKind::Pickle,
        "onnx" => return ArtefactKind::Onnx,
        _ => {}
    }
    // Magic sniff for extensionless blobs (Ollama-layout stores).
    let mut head = [0u8; 4];
    if let Ok(mut file) = std::fs::File::open(path) {
        use std::io::Read;
        if file.read_exact(&mut head).is_ok() {
            if &head == b"GGUF" {
                return ArtefactKind::Gguf;
            }
            if head[0] == 0x80 {
                return ArtefactKind::Pickle;
            }
        }
    }
    ArtefactKind::Other
}

/// True when any path component (or the file name) matches a
/// hard-excluded pattern, case-insensitively.
pub fn is_hard_excluded(path: &Path) -> bool {
    let haystack = path.to_string_lossy().to_ascii_lowercase();
    HARD_EXCLUDED_PATTERNS
        .iter()
        .any(|pattern| haystack.contains(pattern))
}

/// Streamed sha256 of a file, in hex.
pub fn sha256_file(path: &Path) -> TwResult<String> {
    use std::io::Read;
    let mut file = std::fs::File::open(path)?;
    let mut hasher = Sha256::new();
    let mut buffer = vec![0u8; 1 << 20];
    loop {
        let read = file.read(&mut buffer)?;
        if read == 0 {
            break;
        }
        hasher.update(&buffer[..read]);
    }
    Ok(format!("{:x}", hasher.finalize()))
}

/// sha256 of a byte slice, in hex.
pub fn sha256_bytes(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}

/// Census-mode report: kind + hard-exclude only, nothing hashed, nothing
/// scanned. This is what `model_census` serves.
pub fn census_report(path: &Path) -> IntakeReport {
    let kind = kind_of(path);
    let bytes = file_bytes(path);
    let (state, detail) = if is_hard_excluded(path) {
        (
            "hard-excluded",
            "matches the hard-excluded 2026-11 poisoned set by name pattern",
        )
    } else if kind == ArtefactKind::Gguf {
        ("unscanned", "gguf-radar scan required before first use")
    } else {
        (
            "not-a-gguf",
            "outside the GGUF gate's scope; run intake validates hash and format",
        )
    };
    IntakeReport {
        path: path.display().to_string(),
        kind,
        bytes,
        sha256: None,
        intake_state: state.to_owned(),
        detail: detail.to_owned(),
    }
}

fn file_bytes(path: &Path) -> u64 {
    if path.is_dir() {
        let mut total = 0u64;
        if let Ok(entries) = std::fs::read_dir(path) {
            for entry in entries.flatten() {
                if let Ok(metadata) = entry.metadata()
                    && metadata.is_file()
                {
                    total += metadata.len();
                }
            }
        }
        total
    } else {
        std::fs::metadata(path).map(|meta| meta.len()).unwrap_or(0)
    }
}

/// Full intake for use: hash, hard-exclude, then the format's gate.
/// Returns the report on success; a refusal is a `TW-INTAKE` error whose
/// message carries the measured reason.
///
/// # Errors
/// Hard-excluded names, radar blocks or absence, pickle refusal, and
/// format failures all refuse.
pub async fn intake_for_use(config: &Config, path: &Path) -> TwResult<IntakeReport> {
    if !path.exists() {
        return Err(TwError::intake(format!(
            "artefact not found: {}",
            path.display()
        )));
    }
    let kind = kind_of(path);
    if is_hard_excluded(path) {
        return Err(TwError::intake(
            "hard-excluded: matches the 2026-11 poisoned set by name pattern; \
             refused regardless of content",
        ));
    }
    match kind {
        ArtefactKind::Gguf => intake_gguf(config, path).await,
        ArtefactKind::Safetensors => {
            let parsed = SafeTensorsFile::load(path)?;
            let sha = sha256_file(path)?;
            Ok(IntakeReport {
                path: path.display().to_string(),
                kind,
                bytes: file_bytes(path),
                sha256: Some(sha),
                intake_state: "cleared".to_owned(),
                detail: format!(
                    "safetensors structure valid: {} tensors",
                    parsed.tensors.len()
                ),
            })
        }
        ArtefactKind::Directory => intake_directory(path),
        ArtefactKind::Pickle => {
            if config.allow_pickle_artefacts {
                Ok(IntakeReport {
                    path: path.display().to_string(),
                    kind,
                    bytes: file_bytes(path),
                    sha256: Some(sha256_file(path)?),
                    intake_state: "cleared".to_owned(),
                    detail: "pickle artefact admitted by explicit config override; \
                             the estate model-gate scan for this class is still landing"
                        .to_owned(),
                })
            } else {
                Err(TwError::intake(
                    "pickle-family artefact refused: pickle is a code-carrying class \
                     and the estate model-gate that scans it has not landed yet",
                ))
            }
        }
        ArtefactKind::Onnx => Ok(IntakeReport {
            path: path.display().to_string(),
            kind,
            bytes: file_bytes(path),
            sha256: Some(sha256_file(path)?),
            intake_state: "cleared".to_owned(),
            detail: "onnx hash recorded; deep structure validation belongs to the \
                     pending model-gate"
                .to_owned(),
        }),
        ArtefactKind::Other => Err(TwError::intake(
            "unrecognised artefact format; fail-closed refusal",
        )),
    }
}

async fn intake_gguf(config: &Config, path: &Path) -> TwResult<IntakeReport> {
    let radar = config.radar_path().ok_or_else(|| {
        TwError::intake("gguf-radar is not configured (radar_path); GGUF intake refuses unscanned")
    })?;
    if !radar.exists() {
        return Err(TwError::intake(format!(
            "gguf-radar not found at {}",
            radar.display()
        )));
    }
    let sha = sha256_file(path)?;
    let argv = vec![
        radar.display().to_string(),
        "scan".to_owned(),
        "--no-color".to_owned(),
        path.display().to_string(),
    ];
    let outcome = run_bounded(&argv, None, Duration::from_secs(config.radar_timeout_secs)).await?;
    if outcome.timed_out {
        return Err(TwError::intake("gguf-radar scan timed out; fail-closed"));
    }
    let stdout = String::from_utf8_lossy(&outcome.stdout);
    let verdict_line = stdout
        .lines()
        .rev()
        .find(|line| !line.trim().is_empty())
        .map(str::to_owned)
        .unwrap_or_else(|| {
            outcome
                .stderr_tail
                .lines()
                .rev()
                .find(|line| !line.trim().is_empty())
                .unwrap_or("")
                .to_owned()
        })
        .chars()
        .take(300)
        .collect::<String>();
    match outcome.exit_code {
        Some(0) => Ok(IntakeReport {
            path: path.display().to_string(),
            kind: ArtefactKind::Gguf,
            bytes: file_bytes(path),
            sha256: Some(sha),
            intake_state: "cleared".to_owned(),
            detail: format!("gguf-radar CLEAN: {verdict_line}"),
        }),
        Some(2) => Err(TwError::intake(format!(
            "gguf-radar blocked this artefact (SUSPICIOUS or MALICIOUS): {verdict_line}"
        ))),
        other => Err(TwError::intake(format!(
            "gguf-radar exit {other:?} (unreadable or error); fail-closed: {verdict_line}"
        ))),
    }
}

fn intake_directory(path: &Path) -> TwResult<IntakeReport> {
    let mut shards: Vec<PathBuf> = Vec::new();
    let entries = std::fs::read_dir(path)?;
    for entry in entries {
        let entry = entry?;
        let shard = entry.path();
        if shard.extension().and_then(|ext| ext.to_str()) == Some("safetensors") {
            shards.push(shard);
        }
    }
    if shards.is_empty() {
        return Err(TwError::intake(
            "directory artefact holds no .safetensors shards; nothing to validate",
        ));
    }
    if shards.len() > DIR_SHARDS_MAX {
        return Err(TwError::intake("directory artefact exceeds shard bound"));
    }
    shards.sort();
    let mut hashes = Vec::new();
    let mut total = 0u64;
    for shard in &shards {
        SafeTensorsFile::load(shard)?;
        total += file_bytes(shard);
        hashes.push(sha256_file(shard)?);
    }
    let combined = sha256_bytes(hashes.join("\n").as_bytes());
    Ok(IntakeReport {
        path: path.display().to_string(),
        kind: ArtefactKind::Directory,
        bytes: total,
        sha256: Some(combined),
        intake_state: "cleared".to_owned(),
        detail: format!(
            "directory artefact: {} safetensors shards structure-valid",
            shards.len()
        ),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hard_excluded_names_match_by_component() {
        assert!(is_hard_excluded(Path::new(
            "/models/timdedid/qwen3-cyber-UNCENSORED/model.gguf"
        )));
        assert!(is_hard_excluded(Path::new("/models/Mir2k/x.gguf")));
        assert!(!is_hard_excluded(Path::new("/models/qwen3-coder-30b.gguf")));
    }

    #[test]
    fn census_marks_gguf_unscanned() {
        let report = census_report(Path::new("/nonexistent/model.gguf"));
        assert_eq!(report.intake_state, "unscanned");
        assert_eq!(report.kind, ArtefactKind::Gguf);
    }
}
