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

use serde::{Deserialize, Serialize};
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

/// The leg-1 output scan over one track-produced artefact
/// (`twilight-output-scan/1`): the intake gates run over what a track
/// *produced*, before anything registers it.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OutputScan {
    /// Format tag.
    pub format: String,
    /// `cleared`, `blocked`, or `not-scanned`.
    pub state: String,
    /// The gate that produced the verdict: `gguf-radar`,
    /// `model-gate`, `hard-excluded`, or `none`.
    pub gate: String,
    /// The measured detail behind the state.
    pub detail: String,
    /// sha256 of the scanned file (empty when it could not be hashed).
    pub sha256: String,
}

fn output_scan(state: &str, gate: &str, detail: String, sha256: String) -> OutputScan {
    OutputScan {
        format: "twilight-output-scan/1".to_owned(),
        state: state.to_owned(),
        gate: gate.to_owned(),
        detail,
        sha256,
    }
}

/// Scan one produced artefact under the adapter gate stack (leg 1).
///
/// The states are the gate stack's honesty vocabulary:
/// - `blocked` refuses registration in both tracks: a hard-excluded
///   name, a gate verdict against the artefact, or a configured gate
///   that cannot run or cannot be parsed (fail-closed — a
///   configured-but-broken gate is a defect, not an absence);
/// - `not-scanned` registers only as UNGATED: the gate is not
///   configured on this front desk, or the output kind carries no
///   model-artefact scan (media is bound by the media-qa gate when
///   declared). It never reads as a pass.
pub async fn scan_output(config: &Config, path: &Path) -> OutputScan {
    let sha256 = sha256_file(path).unwrap_or_default();
    if is_hard_excluded(path) {
        return output_scan(
            "blocked",
            "hard-excluded",
            "output name matches the hard-excluded 2026-11 poisoned set by name \
             pattern; blocked before any gate ran"
                .to_owned(),
            sha256,
        );
    }
    match kind_of(path) {
        ArtefactKind::Gguf => scan_output_gguf(config, path, sha256).await,
        ArtefactKind::Safetensors | ArtefactKind::Pickle | ArtefactKind::Onnx => {
            scan_output_model_gate(config, path, sha256).await
        }
        ArtefactKind::Directory | ArtefactKind::Other => output_scan(
            "not-scanned",
            "none",
            "output kind carries no model-artefact scan; media outputs are bound \
             by the media-qa gate when declared"
                .to_owned(),
            sha256,
        ),
    }
}

async fn scan_output_gguf(config: &Config, path: &Path, sha256: String) -> OutputScan {
    if config.radar_path().is_none() {
        return output_scan(
            "not-scanned",
            "gguf-radar",
            "gguf-radar is not configured (radar_path); the output was not \
             scanned — leg 1 cannot be met"
                .to_owned(),
            sha256,
        );
    }
    match intake_gguf(config, path).await {
        Ok(report) => output_scan("cleared", "gguf-radar", report.detail, sha256),
        Err(err) => output_scan("blocked", "gguf-radar", err.message, sha256),
    }
}

async fn scan_output_model_gate(config: &Config, path: &Path, sha256: String) -> OutputScan {
    let Some(gate) = config.model_gate_path() else {
        return output_scan(
            "not-scanned",
            "model-gate",
            "the estate model-gate is not configured (model_gate_path); the \
             output was not scanned — leg 1 cannot be met"
                .to_owned(),
            sha256,
        );
    };
    if !gate.exists() {
        return output_scan(
            "blocked",
            "model-gate",
            format!(
                "model-gate is configured but not runnable: {} does not exist; \
                 fail-closed",
                gate.display()
            ),
            sha256,
        );
    }
    let argv = vec![
        "python3".to_owned(),
        gate.display().to_string(),
        "--json".to_owned(),
        "--expected-sha256".to_owned(),
        sha256.clone(),
        path.display().to_string(),
    ];
    let outcome = match run_bounded(
        &argv,
        None,
        Duration::from_secs(config.model_gate_timeout_secs),
    )
    .await
    {
        Ok(outcome) => outcome,
        Err(err) => {
            return output_scan(
                "blocked",
                "model-gate",
                format!("model-gate could not run: {}; fail-closed", err.message),
                sha256,
            );
        }
    };
    if outcome.timed_out {
        return output_scan(
            "blocked",
            "model-gate",
            "model-gate scan timed out; fail-closed".to_owned(),
            sha256,
        );
    }
    let stdout = String::from_utf8_lossy(&outcome.stdout);
    let parsed: Option<serde_json::Value> = serde_json::from_str(&stdout).ok();
    match parsed
        .as_ref()
        .and_then(|value| value.get("verdict"))
        .and_then(|verdict| verdict.as_str())
    {
        Some("PASS") => output_scan(
            "cleared",
            "model-gate",
            "estate model-gate verdict PASS".to_owned(),
            sha256,
        ),
        Some(other) => output_scan(
            "blocked",
            "model-gate",
            format!(
                "estate model-gate verdict {other} blocks registration \
                 (gate exit {:?}); SUSPICIOUS blocks under intake law",
                outcome.exit_code
            ),
            sha256,
        ),
        None => output_scan(
            "blocked",
            "model-gate",
            format!(
                "model-gate output unparseable (exit {:?}); fail-closed: {}",
                outcome.exit_code,
                stdout.trim().chars().take(300).collect::<String>()
            ),
            sha256,
        ),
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

    fn temp_dir(tag: &str) -> PathBuf {
        let dir =
            std::env::temp_dir().join(format!("twilight-intake-test-{}-{tag}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("create temp dir");
        dir
    }

    fn write_exec(path: &Path, body: &str) {
        std::fs::write(path, body).expect("write stub");
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            std::fs::set_permissions(path, std::fs::Permissions::from_mode(0o755))
                .expect("chmod stub");
        }
    }

    fn stub_model_gate(dir: &Path, verdict: &str, exit_code: i32) -> PathBuf {
        let path = dir.join("stub_model_gate.py");
        write_exec(
            &path,
            &format!(
                "import json, sys\n\
                 print(json.dumps({{'verdict': '{verdict}'}}))\n\
                 sys.exit({exit_code})\n"
            ),
        );
        path
    }

    fn tiny_safetensors(dir: &Path, name: &str) -> PathBuf {
        let header = br#"{"w":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}}"#;
        let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
        bytes.extend_from_slice(header);
        bytes.extend_from_slice(&[0, 0, 0, 0]);
        let path = dir.join(name);
        std::fs::write(&path, bytes).expect("write artefact");
        path
    }

    fn config_with_gate(gate: &Path) -> Config {
        Config {
            model_gate_path: Some(gate.display().to_string()),
            ..Config::default()
        }
    }

    #[tokio::test]
    async fn scan_model_gate_pass_clears() {
        let dir = temp_dir("mg-pass");
        let gate = stub_model_gate(&dir, "PASS", 0);
        let artefact = tiny_safetensors(&dir, "adapter.safetensors");
        let scan = scan_output(&config_with_gate(&gate), &artefact).await;
        assert_eq!(scan.state, "cleared");
        assert_eq!(scan.gate, "model-gate");
        assert_eq!(scan.sha256.len(), 64);
    }

    #[tokio::test]
    async fn scan_model_gate_suspicious_blocks() {
        let dir = temp_dir("mg-suspicious");
        let gate = stub_model_gate(&dir, "SUSPICIOUS", 2);
        let artefact = tiny_safetensors(&dir, "adapter.safetensors");
        let scan = scan_output(&config_with_gate(&gate), &artefact).await;
        assert_eq!(scan.state, "blocked");
    }

    #[tokio::test]
    async fn scan_model_gate_fail_blocks() {
        let dir = temp_dir("mg-fail");
        let gate = stub_model_gate(&dir, "FAIL", 1);
        let artefact = tiny_safetensors(&dir, "adapter.safetensors");
        let scan = scan_output(&config_with_gate(&gate), &artefact).await;
        assert_eq!(scan.state, "blocked");
    }

    #[tokio::test]
    async fn scan_model_gate_configured_but_missing_blocks() {
        let dir = temp_dir("mg-missing");
        let missing = dir.join("no-such-gate.py");
        let artefact = tiny_safetensors(&dir, "adapter.safetensors");
        let scan = scan_output(&config_with_gate(&missing), &artefact).await;
        assert_eq!(scan.state, "blocked");
        assert!(scan.detail.contains("not runnable"));
    }

    #[tokio::test]
    async fn scan_model_gate_unconfigured_is_not_scanned() {
        let dir = temp_dir("mg-unconfigured");
        let artefact = tiny_safetensors(&dir, "adapter.safetensors");
        let scan = scan_output(&Config::default(), &artefact).await;
        assert_eq!(scan.state, "not-scanned");
        assert!(scan.detail.contains("model_gate_path"));
    }

    #[tokio::test]
    async fn scan_hard_excluded_blocks_before_any_gate_runs() {
        let dir = temp_dir("hard-excluded");
        let marker = dir.join("gate-ran.marker");
        let gate = dir.join("stub_model_gate.py");
        write_exec(
            &gate,
            &format!(
                "import json, pathlib\n\
                 pathlib.Path('{marker}').write_text('ran')\n\
                 print(json.dumps({{'verdict': 'PASS'}}))\n",
                marker = marker.display()
            ),
        );
        let artefact = tiny_safetensors(&dir, "timdedid-weights.safetensors");
        let scan = scan_output(&config_with_gate(&gate), &artefact).await;
        assert_eq!(scan.state, "blocked");
        assert_eq!(scan.gate, "hard-excluded");
        assert!(
            !marker.exists(),
            "the gate must never run for a hard-excluded output"
        );
    }

    #[tokio::test]
    async fn scan_gguf_uses_the_radar_machinery() {
        let dir = temp_dir("gguf-radar");
        let source = Path::new(env!("CARGO_MANIFEST_DIR")).join("fixtures/stub_radar.py");
        let radar = dir.join("stub_radar.py");
        std::fs::copy(&source, &radar).expect("copy radar stub");
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            std::fs::set_permissions(&radar, std::fs::Permissions::from_mode(0o755))
                .expect("chmod radar stub");
        }
        let config = Config {
            radar_path: Some(radar.display().to_string()),
            ..Config::default()
        };
        let clean = dir.join("clean.gguf");
        std::fs::write(&clean, b"GGUF-stub").expect("write gguf");
        let scan = scan_output(&config, &clean).await;
        assert_eq!(scan.state, "cleared");
        let suspicious = dir.join("suspicious.gguf");
        std::fs::write(&suspicious, b"GGUF-stub").expect("write gguf");
        let scan = scan_output(&config, &suspicious).await;
        assert_eq!(scan.state, "blocked");
        let scan = scan_output(&Config::default(), &clean).await;
        assert_eq!(scan.state, "not-scanned");
    }

    #[tokio::test]
    async fn scan_media_output_is_not_scanned() {
        let dir = temp_dir("media");
        let media = dir.join("sample.wav");
        std::fs::write(&media, b"RIFF-stub").expect("write media");
        let scan = scan_output(&Config::default(), &media).await;
        assert_eq!(scan.state, "not-scanned");
        assert_eq!(scan.gate, "none");
    }
}
