//! The fine-tune track: jobs, the GPU idle gate, trainer adapters, and
//! gate hooks.
//!
//! Discipline, identical in shape to the sibling estate track:
//! - A job trains on a *manifest*, never a bare directory; the manifest
//!   is re-verified before the trainer starts.
//! - A GPU job declares the VRAM it needs and waits for the estate idle
//!   gate (consecutive samples under the utilisation ceiling with
//!   enough free memory). The protected device (the A6000 queue) is
//!   never a target and never preempted.
//! - Trainers are adapters behind one interface: `torch_script` (the
//!   estate's torch fine-tune shape — a configured script that receives
//!   a job spec and returns a receipt) and `ai_toolkit` (the ai-toolkit
//!   shape — a generated job config the configured command consumes).
//!   Twilight owns the gates and the record; the adapter owns the math.
//! - Declared gates run as first-class steps after training. A FAIL
//!   blocks registration; every verdict lands in the run record.
//! - Registration sits behind the adapter gate stack: a declared
//!   base pin is compared at the boundary (leg 2), the produced
//!   artefact is scanned before it registers (leg 1), and serving
//!   eligibility is computed from the verdicts (leg 3) — a zero-gate
//!   job registers UNGATED, never silently eligible.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

use serde::{Deserialize, Serialize};

use crate::config::Config;
use crate::errors::{TwError, TwResult};
use crate::intake::sha256_file;
use crate::manifest;
use crate::proc::run_bounded;
use crate::registry::{ArtefactRecord, BaseRef, GateVerdict};
use crate::store;
use crate::time::{now_unix, now_utc_string};

/// Gates a job may declare.
pub const KNOWN_GATES: &[&str] = &["g-ident", "media-qa"];
/// Adapters a job may name.
pub const KNOWN_ADAPTERS: &[&str] = &["torch_script", "ai_toolkit"];
/// Declared VRAM ceiling (sanity bound, 1 TiB).
pub const NEED_MIB_MAX: u64 = 1_048_576;

static JOB_COUNTER: AtomicU64 = AtomicU64::new(0);

/// The immutable part of a fine-tune job, as submitted.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FinetuneSpec {
    /// Dataset manifest hash the job trains on.
    pub manifest_hash: String,
    /// Base artefact path.
    pub base_path: String,
    /// Base artefact sha256, from intake at submission time.
    pub base_sha256: String,
    /// Base digest pin declared by the submitter (leg 2): when set,
    /// registration refuses unless it equals `base_sha256`, the
    /// digest intake measured at submission.
    #[serde(default)]
    pub base_pin_sha256: Option<String>,
    /// `torch_script` or `ai_toolkit`.
    pub adapter: String,
    /// The recipe (hyper-parameters), echoed into the artefact record.
    pub recipe: serde_json::Value,
    /// Declared gate names.
    pub gates: Vec<String>,
    /// g-ident: reference image for identity scoring.
    pub g_ident_reference: Option<String>,
    /// g-ident: enrolment-calibrated distance threshold, when the job
    /// declares one. Without it the distance is recorded, not judged.
    pub g_ident_threshold: Option<f64>,
    /// media-qa: preset name (default `web`).
    pub media_qa_preset: Option<String>,
    /// `gpu` or `cpu`.
    pub device: String,
    /// VRAM the job declares it needs, MiB (GPU jobs).
    pub need_mib: u64,
}

/// A job run record (`twilight-job/1`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct JobRecord {
    /// Format tag.
    pub format: String,
    /// Job id.
    pub job_id: String,
    /// Job kind (`finetune`).
    pub kind: String,
    /// queued | waiting-idle | training | gating | done | blocked | failed
    pub state: String,
    /// Creation stamp, UTC.
    pub created_utc: String,
    /// Creation time, Unix seconds (deadline math).
    pub created_unix: u64,
    /// Last update stamp, UTC.
    pub updated_utc: String,
    /// The submitted spec.
    pub spec: FinetuneSpec,
    /// Gate verdicts, filled as gates run.
    pub gates: Vec<GateVerdict>,
    /// The registered artefact id, when done.
    pub artefact_id: Option<String>,
    /// The failure or block reason, when not done.
    pub error: Option<String>,
    /// Bounded tail of the trainer's output.
    pub log_tail: String,
}

/// A fresh job id: time + pid + counter, path-safe by construction.
pub fn new_job_id() -> String {
    let count = JOB_COUNTER.fetch_add(1, Ordering::SeqCst);
    format!("job-{}-{}-{}", now_unix(), std::process::id(), count)
}

/// Validate a spec before it is queued.
///
/// # Errors
/// Unknown adapter or gate, unconfigured adapter command, non-object
/// recipe, or an out-of-range VRAM declaration.
pub fn validate_spec(config: &Config, spec: &FinetuneSpec) -> TwResult<()> {
    if !KNOWN_ADAPTERS.contains(&spec.adapter.as_str()) {
        return Err(TwError::param(format!(
            "unknown adapter {}; known: {}",
            spec.adapter,
            KNOWN_ADAPTERS.join(", ")
        )));
    }
    let configured = match spec.adapter.as_str() {
        "torch_script" => config.adapters.torch_script_command.is_some(),
        _ => config.adapters.ai_toolkit_command.is_some(),
    };
    if !configured {
        return Err(TwError::gated(format!(
            "adapter {} has no configured command; the track refuses to queue \
             a job it cannot run",
            spec.adapter
        )));
    }
    if !spec.recipe.is_object() {
        return Err(TwError::param("recipe must be a JSON object"));
    }
    for gate in &spec.gates {
        if !KNOWN_GATES.contains(&gate.as_str()) {
            return Err(TwError::param(format!(
                "unknown gate {gate}; known: {}",
                KNOWN_GATES.join(", ")
            )));
        }
    }
    if spec.device != "gpu" && spec.device != "cpu" {
        return Err(TwError::param("device must be \"gpu\" or \"cpu\""));
    }
    if spec.device == "gpu" && (spec.need_mib == 0 || spec.need_mib > NEED_MIB_MAX) {
        return Err(TwError::param(
            "a GPU job must declare need_mib in 1..=1048576",
        ));
    }
    if let Some(threshold) = spec.g_ident_threshold
        && !(0.0..=2.0).contains(&threshold)
    {
        return Err(TwError::param("g_ident_threshold out of range 0..=2"));
    }
    Ok(())
}

/// Create and store a queued job record.
pub fn create_job(state_dir: &Path, spec: FinetuneSpec) -> TwResult<JobRecord> {
    store::ensure_layout(state_dir)?;
    let job = JobRecord {
        format: "twilight-job/1".to_owned(),
        job_id: new_job_id(),
        kind: "finetune".to_owned(),
        state: "queued".to_owned(),
        created_utc: now_utc_string(),
        created_unix: now_unix(),
        updated_utc: now_utc_string(),
        spec,
        gates: Vec::new(),
        artefact_id: None,
        error: None,
        log_tail: String::new(),
    };
    save_job(state_dir, &job)?;
    Ok(job)
}

/// Load a job record.
pub fn load_job(state_dir: &Path, job_id: &str) -> TwResult<JobRecord> {
    store::validate_id(job_id)?;
    store::read_json(&store::record_path(state_dir, "jobs", job_id))
}

/// Persist a job record, refreshing its update stamp.
pub fn save_job(state_dir: &Path, job: &JobRecord) -> TwResult<()> {
    let mut job = job.clone();
    job.updated_utc = now_utc_string();
    store::write_json_atomic(&store::record_path(state_dir, "jobs", &job.job_id), &job)
}

/// List job ids, sorted, bounded page with total count.
pub fn list_job_ids(state_dir: &Path, offset: usize, limit: usize) -> (Vec<String>, usize) {
    let all = store::list_record_ids(&state_dir.join("jobs"), crate::registry::LIST_PAGE_MAX * 64);
    let total = all.len();
    let page = all
        .into_iter()
        .skip(offset)
        .take(limit.min(crate::registry::LIST_PAGE_MAX))
        .collect();
    (page, total)
}

/// Spawn the detached runner for a queued job. The runner is this same
/// binary with the `job-runner` subcommand; its output lands in the
/// job's log file. The server never trains in-process.
pub fn spawn_runner(state_dir: &Path, config_path: Option<&Path>, job_id: &str) -> TwResult<()> {
    use std::os::unix::process::CommandExt;
    let exe = std::env::current_exe()?;
    let log_path = state_dir.join("jobs").join(format!("{job_id}.log"));
    let log = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(&log_path)?;
    let log_err = log.try_clone()?;
    let mut command = std::process::Command::new(exe);
    if let Some(path) = config_path {
        command.arg("--config").arg(path);
    }
    command
        .arg("job-runner")
        .arg("--job")
        .arg(job_id)
        .stdin(std::process::Stdio::null())
        .stdout(log)
        .stderr(log_err)
        .process_group(0);
    command.spawn()?;
    Ok(())
}

async fn gpu_snapshot(index: u32) -> TwResult<(u64, u64, u32)> {
    let argv = vec![
        "nvidia-smi".to_owned(),
        "-i".to_owned(),
        index.to_string(),
        "--query-gpu=memory.free,memory.total,utilization.gpu".to_owned(),
        "--format=csv,noheader,nounits".to_owned(),
    ];
    let outcome = run_bounded(&argv, None, Duration::from_secs(15)).await?;
    if outcome.exit_code != Some(0) {
        return Err(TwError::exec(format!(
            "nvidia-smi failed: {}",
            outcome.stderr_tail.trim()
        )));
    }
    let text = String::from_utf8_lossy(&outcome.stdout);
    let fields: Vec<&str> = text.trim().split(',').map(str::trim).collect();
    if fields.len() != 3 {
        return Err(TwError::exec("nvidia-smi output shape unexpected"));
    }
    let parse = |idx: usize| {
        fields[idx]
            .parse::<u64>()
            .map_err(|_| TwError::exec("nvidia-smi numeric field unparsable"))
    };
    Ok((
        parse(0)?,
        parse(1)?,
        u32::try_from(parse(2)?).unwrap_or(u32::MAX),
    ))
}

fn remaining(deadline_unix: u64) -> Duration {
    Duration::from_secs(deadline_unix.saturating_sub(now_unix()).max(1))
}

/// The idle gate: poll the target device until it shows enough free
/// memory under the utilisation ceiling for the configured number of
/// consecutive samples, or the deadline fires.
async fn wait_for_idle(config: &Config, need_mib: u64, deadline_unix: u64) -> TwResult<()> {
    let index = config.gpu.device_index;
    if index == config.gpu.protected_device_index {
        return Err(TwError::gated(
            "configured device is the protected device; refusing",
        ));
    }
    let (_, total_mib, _) = gpu_snapshot(index).await?;
    if need_mib > total_mib {
        return Err(TwError::gated(format!(
            "job declares {need_mib} MiB but device {index} holds {total_mib} MiB; \
             unsatisfiable, refusing rather than queueing forever"
        )));
    }
    let mut consecutive = 0u32;
    loop {
        if now_unix() >= deadline_unix {
            return Err(TwError::gated(
                "idle-gate deadline reached; the device never went idle",
            ));
        }
        let (free_mib, _, util_pct) = gpu_snapshot(index).await?;
        if free_mib >= need_mib && util_pct <= config.gpu.idle_util_max_pct {
            consecutive += 1;
            if consecutive >= config.gpu.idle_samples {
                return Ok(());
            }
        } else {
            consecutive = 0;
        }
        tokio::time::sleep(Duration::from_secs(config.gpu.idle_interval_secs)).await;
    }
}

fn work_dir(state_dir: &Path, job_id: &str) -> PathBuf {
    state_dir.join("jobs").join(format!("{job_id}.work"))
}

/// Run the trainer adapter; returns the produced artefact path.
async fn run_adapter(
    config: &Config,
    state_dir: &Path,
    job: &JobRecord,
    manifest_root: &Path,
    deadline_unix: u64,
) -> TwResult<(PathBuf, String)> {
    let work = work_dir(state_dir, &job.job_id);
    std::fs::create_dir_all(&work)?;
    let spec_path = work.join("job_spec.json");
    let spec_doc = serde_json::json!({
        "format": "twilight-job-spec/1",
        "job_id": job.job_id,
        "adapter": job.spec.adapter,
        "base_path": job.spec.base_path,
        "base_sha256": job.spec.base_sha256,
        "base_pin_sha256": job.spec.base_pin_sha256,
        "dataset_root": manifest_root.display().to_string(),
        "dataset_manifest": job.spec.manifest_hash,
        "device": job.spec.device,
        "need_mib": job.spec.need_mib,
        "output_dir": work.join("out").display().to_string(),
        "recipe": job.spec.recipe,
    });
    std::fs::write(
        &spec_path,
        serde_json::to_string_pretty(&spec_doc)
            .map_err(|err| TwError::exec(format!("spec serialize: {err}")))?,
    )?;
    let timeout = remaining(deadline_unix);
    match job.spec.adapter.as_str() {
        "torch_script" => {
            let mut argv = config
                .adapters
                .torch_script_command
                .clone()
                .unwrap_or_default();
            argv.push(spec_path.display().to_string());
            let outcome = run_bounded(&argv, Some(&work), timeout).await?;
            let tail = tail_of(&outcome);
            if outcome.timed_out || outcome.exit_code != Some(0) {
                return Err(TwError::exec(format!(
                    "trainer exited {:?}: {tail}",
                    outcome.exit_code
                )));
            }
            let receipt_text = std::fs::read_to_string(work.join("receipt.json"))
                .map_err(|_| TwError::exec("trainer wrote no receipt.json"))?;
            let receipt: serde_json::Value = serde_json::from_str(&receipt_text)
                .map_err(|err| TwError::exec(format!("receipt malformed: {err}")))?;
            let artefact = receipt
                .get("artefact_path")
                .and_then(|value| value.as_str())
                .ok_or_else(|| TwError::exec("receipt names no artefact_path"))?;
            let path = resolve_in(&work, artefact);
            if !path.is_file() {
                return Err(TwError::exec("receipt artefact_path does not exist"));
            }
            Ok((path, tail))
        }
        "ai_toolkit" => {
            let mut generated = job.spec.recipe.clone();
            let object = generated
                .as_object_mut()
                .ok_or_else(|| TwError::param("recipe must be a JSON object"))?;
            object.insert(
                "dataset_root".to_owned(),
                serde_json::Value::String(manifest_root.display().to_string()),
            );
            object.insert(
                "base_model_path".to_owned(),
                serde_json::Value::String(job.spec.base_path.clone()),
            );
            object.insert(
                "output_dir".to_owned(),
                serde_json::Value::String(work.join("out").display().to_string()),
            );
            let output_path = object
                .get("output_path")
                .and_then(|value| value.as_str())
                .map(str::to_owned)
                .ok_or_else(|| TwError::param("ai_toolkit recipe must name output_path"))?;
            let config_path = work.join("ai_toolkit_job.json");
            std::fs::write(
                &config_path,
                serde_json::to_string_pretty(&generated)
                    .map_err(|err| TwError::exec(format!("config serialize: {err}")))?,
            )?;
            let mut argv = config
                .adapters
                .ai_toolkit_command
                .clone()
                .unwrap_or_default();
            argv.push(config_path.display().to_string());
            let outcome = run_bounded(&argv, Some(&work), timeout).await?;
            let tail = tail_of(&outcome);
            if outcome.timed_out || outcome.exit_code != Some(0) {
                return Err(TwError::exec(format!(
                    "ai-toolkit adapter exited {:?}: {tail}",
                    outcome.exit_code
                )));
            }
            let path = resolve_in(&work, &output_path);
            if !path.is_file() {
                return Err(TwError::exec(
                    "ai-toolkit recipe output_path does not exist after the run",
                ));
            }
            Ok((path, tail))
        }
        other => Err(TwError::param(format!("unknown adapter {other}"))),
    }
}

fn resolve_in(base: &Path, path: &str) -> PathBuf {
    let candidate = Path::new(path);
    if candidate.is_absolute() {
        candidate.to_path_buf()
    } else {
        base.join(candidate)
    }
}

fn tail_of(outcome: &crate::proc::ProcOutcome) -> String {
    let stdout = String::from_utf8_lossy(&outcome.stdout);
    let mut text = format!("{stdout}\n{}", outcome.stderr_tail);
    if text.len() > 2_000 {
        text = text[text.len() - 2_000..].to_owned();
    }
    text.trim().to_owned()
}

fn is_image(path: &Path) -> bool {
    matches!(
        path.extension().and_then(|ext| ext.to_str()).map(|ext| ext.to_ascii_lowercase()),
        Some(ref ext) if ["png", "jpg", "jpeg", "webp"].contains(&ext.as_str())
    )
}

fn is_media(path: &Path) -> bool {
    matches!(
        path.extension().and_then(|ext| ext.to_str()).map(|ext| ext.to_ascii_lowercase()),
        Some(ref ext) if ["wav", "mp3", "flac", "m4a", "ogg", "mp4", "mov", "mkv", "webm", "png", "jpg", "jpeg"].contains(&ext.as_str())
    )
}

/// Run the declared gates over a produced artefact.
async fn run_gates(config: &Config, spec: &FinetuneSpec, artefact: &Path) -> Vec<GateVerdict> {
    let mut verdicts = Vec::new();
    for gate in &spec.gates {
        let verdict = match gate.as_str() {
            "g-ident" => gate_g_ident(config, spec, artefact).await,
            "media-qa" => gate_media_qa(config, spec, artefact).await,
            other => GateVerdict {
                name: other.to_owned(),
                verdict: "fail".to_owned(),
                detail: "unknown gate".to_owned(),
            },
        };
        verdicts.push(verdict);
    }
    verdicts
}

async fn gate_g_ident(config: &Config, spec: &FinetuneSpec, artefact: &Path) -> GateVerdict {
    let name = "g-ident".to_owned();
    let Some(reference) = &spec.g_ident_reference else {
        return GateVerdict {
            name,
            verdict: "not-applicable".to_owned(),
            detail: "no reference image declared for this job".to_owned(),
        };
    };
    if !is_image(artefact) {
        return GateVerdict {
            name,
            verdict: "not-applicable".to_owned(),
            detail: "artefact is not an image; identity scoring does not apply".to_owned(),
        };
    }
    let Some(command) = &config.gates.g_ident_command else {
        return GateVerdict {
            name,
            verdict: "not-configured".to_owned(),
            detail: "gates.g_ident_command is not configured".to_owned(),
        };
    };
    let mut argv = command.clone();
    argv.push(reference.clone());
    argv.push(artefact.display().to_string());
    match run_bounded(&argv, None, Duration::from_secs(600)).await {
        Ok(outcome) if outcome.exit_code == Some(0) => {
            let text = String::from_utf8_lossy(&outcome.stdout);
            match extract_distance(&text) {
                Some(distance) => match spec.g_ident_threshold {
                    Some(threshold) => GateVerdict {
                        name,
                        verdict: if distance <= threshold {
                            "pass".to_owned()
                        } else {
                            "fail".to_owned()
                        },
                        detail: format!(
                            "identity distance {distance:.3} vs enrolment threshold {threshold:.3} \
                             (internal measurement instrument; per-production calibration)"
                        ),
                    },
                    None => GateVerdict {
                        name,
                        verdict: "recorded".to_owned(),
                        detail: format!(
                            "identity distance {distance:.3}; no threshold declared, \
                             recorded without judgement"
                        ),
                    },
                },
                None => GateVerdict {
                    name,
                    verdict: "fail".to_owned(),
                    detail: "g-ident stage produced no parseable distance".to_owned(),
                },
            }
        }
        Ok(outcome) => GateVerdict {
            name,
            verdict: "fail".to_owned(),
            detail: format!(
                "g-ident stage exited {:?}: {}",
                outcome.exit_code,
                outcome.stderr_tail.trim()
            ),
        },
        Err(err) => GateVerdict {
            name,
            verdict: "fail".to_owned(),
            detail: err.message.clone(),
        },
    }
}

/// Find the last JSON object in a tool's stdout and read its numeric
/// `distance` field. The g-ident stage prints fence headers around its
/// JSON; the JSON is the measurement.
fn extract_distance(stdout: &str) -> Option<f64> {
    for line in stdout.lines().rev() {
        if let Ok(value) = serde_json::from_str::<serde_json::Value>(line.trim())
            && let Some(distance) = value.get("distance").and_then(|d| d.as_f64())
        {
            return Some(distance);
        }
    }
    // Fall back to a whole-output parse (pretty-printed JSON).
    let value = serde_json::from_str::<serde_json::Value>(stdout).ok()?;
    value.get("distance").and_then(|d| d.as_f64())
}

async fn gate_media_qa(config: &Config, spec: &FinetuneSpec, artefact: &Path) -> GateVerdict {
    let name = "media-qa".to_owned();
    if !is_media(artefact) {
        return GateVerdict {
            name,
            verdict: "not-applicable".to_owned(),
            detail: "artefact is not a media file".to_owned(),
        };
    }
    let Some(command) = &config.gates.media_qa_command else {
        return GateVerdict {
            name,
            verdict: "not-configured".to_owned(),
            detail: "gates.media_qa_command is not configured".to_owned(),
        };
    };
    let mut argv = command.clone();
    argv.push("--preset".to_owned());
    argv.push(
        spec.media_qa_preset
            .clone()
            .unwrap_or_else(|| "web".to_owned()),
    );
    argv.push(artefact.display().to_string());
    match run_bounded(&argv, None, Duration::from_secs(600)).await {
        Ok(outcome) => {
            let summary = String::from_utf8_lossy(&outcome.stdout)
                .lines()
                .last()
                .unwrap_or("")
                .chars()
                .take(300)
                .collect::<String>();
            GateVerdict {
                name,
                verdict: if outcome.exit_code == Some(0) {
                    "pass".to_owned()
                } else {
                    "fail".to_owned()
                },
                detail: format!("media-qa exit {:?}: {summary}", outcome.exit_code),
            }
        }
        Err(err) => GateVerdict {
            name,
            verdict: "fail".to_owned(),
            detail: err.message.clone(),
        },
    }
}

/// The runner body: idle gate → trainer → gates → registry.
/// Every transition is persisted; a failure leaves a `failed` or
/// `blocked` record with the reason, never a vanished job.
pub async fn run_job(config: &Config, state_dir: &Path, job_id: &str) -> TwResult<()> {
    let mut job = load_job(state_dir, job_id)?;
    let deadline_unix = job.created_unix + config.gpu.job_deadline_secs;
    let result = run_job_inner(config, state_dir, &mut job, deadline_unix).await;
    if let Err(err) = result {
        job.state = "failed".to_owned();
        job.error = Some(truncate(&err.message, 500));
        let _ = save_job(state_dir, &job);
        return Err(err);
    }
    Ok(())
}

fn truncate(text: &str, max: usize) -> String {
    text.chars().take(max).collect()
}

async fn run_job_inner(
    config: &Config,
    state_dir: &Path,
    job: &mut JobRecord,
    deadline_unix: u64,
) -> TwResult<()> {
    // Re-verify the frozen dataset before anything trains on it.
    let loaded = manifest::load_manifest(state_dir, &job.spec.manifest_hash)?;
    manifest::verify_manifest(&loaded)?;
    let manifest_root = PathBuf::from(&loaded.root);

    if job.spec.device == "gpu" {
        job.state = "waiting-idle".to_owned();
        save_job(state_dir, job)?;
        wait_for_idle(config, job.spec.need_mib, deadline_unix).await?;
    }

    job.state = "training".to_owned();
    save_job(state_dir, job)?;
    let (artefact_path, tail) =
        run_adapter(config, state_dir, job, &manifest_root, deadline_unix).await?;
    job.log_tail = tail;

    job.state = "gating".to_owned();
    save_job(state_dir, job)?;
    let verdicts = run_gates(config, &job.spec, &artefact_path).await;
    job.gates = verdicts;
    if job.gates.iter().any(|gate| gate.verdict == "fail") {
        job.state = "blocked".to_owned();
        job.error =
            Some("a declared gate returned FAIL; the artefact was not registered".to_owned());
        save_job(state_dir, job)?;
        return Ok(());
    }

    // Leg 2 at the registration boundary: a declared base pin must
    // equal the digest intake measured at submission, or nothing
    // registers.
    if let Err(err) =
        crate::registry::check_base_pin(job.spec.base_pin_sha256.as_deref(), &job.spec.base_sha256)
    {
        job.state = "blocked".to_owned();
        job.error = Some(truncate(&err.message, 500));
        save_job(state_dir, job)?;
        return Ok(());
    }

    // Leg 1: the produced artefact itself passes the output scan
    // before anything registers it. A blocked scan blocks the job,
    // exactly as a FAIL gate verdict does.
    let scan = crate::intake::scan_output(config, &artefact_path).await;
    if scan.state == "blocked" {
        job.state = "blocked".to_owned();
        job.error = Some(truncate(
            &format!(
                "output_scan blocked the artefact (gate {}): {}",
                scan.gate, scan.detail
            ),
            500,
        ));
        save_job(state_dir, job)?;
        return Ok(());
    }
    let (serving_eligible, ungated_reason) =
        crate::registry::serving_eligibility(&job.gates, &scan);

    let sha = sha256_file(&artefact_path)?;
    let record = ArtefactRecord {
        format: "twilight-artefact/1".to_owned(),
        id: sha.clone(),
        kind: "finetuned".to_owned(),
        path: artefact_path.display().to_string(),
        bytes: std::fs::metadata(&artefact_path)?.len(),
        created_utc: now_utc_string(),
        operation: format!("fine-tune via {} adapter", job.spec.adapter),
        base: Some(BaseRef {
            path: job.spec.base_path.clone(),
            sha256: job.spec.base_sha256.clone(),
        }),
        dataset_manifest: Some(job.spec.manifest_hash.clone()),
        recipe: job.spec.recipe.clone(),
        gates: job.gates.clone(),
        job_id: Some(job.job_id.clone()),
        serving_eligible,
        ungated_reason,
        output_scan: Some(scan),
    };
    crate::registry::register(state_dir, &record)?;
    job.artefact_id = Some(sha);
    job.state = "done".to_owned();
    save_job(state_dir, job)?;
    Ok(())
}
