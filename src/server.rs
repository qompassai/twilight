//! The MCP server: modern era only, twelve tools, three groups.
//!
//! Era discipline (fleet law, twilight's own implementation):
//! - The handler advertises exactly one protocol version, 2026-07-28,
//!   whose sessions open with `server/discover`. The framework refuses
//!   a legacy `initialize` negotiate with the typed
//!   UNSUPPORTED_PROTOCOL_VERSION error (-32022), and this handler
//!   additionally refuses every tool call that arrives before
//!   `server/discover` with the same typed error.
//! - Caller parameter faults are protocol errors (-32602). Domain
//!   outcomes — a gate refusing, an intake block, a missing record —
//!   ride successful responses as `isError` payloads with stable TW-*
//!   codes. A refusal is never dressed up as a fake success.
//! - Every input schema is an object with an explicit `properties`
//!   key; every list is bounded with code-computed counts; every tool
//!   carries annotations from birth.
//!
//! Tool groups (role-shaped):
//! - **front desk** — `twilight_info`, `engine_detect`,
//!   `engine_health`, `model_census`, `track_plan`;
//! - **tracks** — `dataset_manifest_create`, `finetune_run`,
//!   `abliteration_run`;
//! - **records** — `job_status`, `job_list`, `artefact_list`,
//!   `artefact_verify`.

use std::borrow::Cow;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use rmcp::ErrorData as McpError;
use rmcp::ServiceExt;
use rmcp::handler::server::ServerHandler;
use rmcp::model::{
    CallToolRequestParams, CallToolResponse, CallToolResult, ContentBlock, DiscoverResult,
    ErrorCode, ErrorData, ExtensionCapabilities, Implementation, ListResourcesResult,
    ListToolsResult, PaginatedRequestParams, ProtocolVersion, ReadResourceRequestParams,
    ReadResourceResponse, ReadResourceResult, ResourceContents, ServerCapabilities, ServerConfig,
    Tool, ToolAnnotations,
};
use rmcp::service::{RequestContext, RoleServer};
use serde_json::{Map, Value, json};

use crate::AppState;
use crate::abliterate;
use crate::app;
use crate::census;
use crate::errors::{TwError, TwResult};
use crate::intake::{self, ArtefactKind};
use crate::jobs::{self, FinetuneSpec};
use crate::manifest;
use crate::probes;
use crate::registry::{self, ArtefactRecord, BaseRef, GateVerdict};
use crate::safetensors::SafeTensorsFile;
use crate::store;
use crate::time::now_utc_string;

/// The one protocol version this server speaks.
pub const PROTOCOL: ProtocolVersion = ProtocolVersion::V_2026_07_28;

/// The MCP server handler.
pub struct TwilightServer {
    state: Arc<AppState>,
    discovered: AtomicBool,
}

impl TwilightServer {
    /// Build a handler over shared state.
    pub fn new(state: Arc<AppState>) -> Self {
        Self {
            state,
            discovered: AtomicBool::new(false),
        }
    }

    fn era_gate(&self) -> Result<(), McpError> {
        if self.discovered.load(Ordering::SeqCst) {
            Ok(())
        } else {
            Err(ErrorData::new(
                ErrorCode::UNSUPPORTED_PROTOCOL_VERSION,
                "session must open with server/discover (protocol 2026-07-28)",
                Some(json!({ "supported": ["2026-07-28"] })),
            ))
        }
    }

    async fn dispatch(&self, name: &str, args: &Map<String, Value>) -> TwResult<Value> {
        match name {
            "twilight_info" => self.tool_info(),
            "engine_detect" => self.tool_engine_detect().await,
            "engine_health" => self.tool_engine_health(args).await,
            "model_census" => self.tool_model_census(args),
            "track_plan" => self.tool_track_plan(args),
            "dataset_manifest_create" => self.tool_manifest_create(args),
            "finetune_run" => self.tool_finetune_run(args).await,
            "abliteration_run" => self.tool_abliteration_run(args).await,
            "job_status" => self.tool_job_status(args),
            "job_list" => self.tool_job_list(args),
            "artefact_list" => self.tool_artefact_list(args),
            "artefact_verify" => self.tool_artefact_verify(args),
            other => Err(TwError::param(format!("unknown tool {other}"))),
        }
    }

    /// Gather the Apps board snapshot at read time from the
    /// backing tools themselves, so the board can never drift
    /// from what the tools answer. Each section that faults is
    /// carried as an `error` field, never a partial page.
    /// Bound: health is probed once per configured engine and
    /// full job records are fetched for at most ten jobs.
    async fn board_payload(&self) -> Value {
        let empty = Map::new();
        let section = |result: TwResult<Value>| match result {
            Ok(value) => value,
            Err(err) => json!({"error": err.message}),
        };
        let engines = section(self.dispatch("engine_detect", &empty).await);
        let mut health = Map::new();
        for engine in &self.state.config.engines {
            let mut args = Map::new();
            args.insert("name".to_string(), Value::String(engine.name.clone()));
            health.insert(
                engine.name.clone(),
                section(self.dispatch("engine_health", &args).await),
            );
        }
        let models = section(self.dispatch("model_census", &empty).await);
        let artefacts = section(self.dispatch("artefact_list", &empty).await);
        let jobs = section(self.dispatch("job_list", &empty).await);
        let mut job_details = Map::new();
        if let Some(list) = jobs.get("jobs").and_then(Value::as_array) {
            for job in list.iter().take(10) {
                if let Some(id) = job.get("job_id").and_then(Value::as_str) {
                    let mut args = Map::new();
                    args.insert("job_id".to_string(), Value::String(id.to_string()));
                    job_details.insert(
                        id.to_string(),
                        section(self.dispatch("job_status", &args).await),
                    );
                }
            }
        }
        json!({
            "engine_detect": engines,
            "engine_health": Value::Object(health),
            "model_census": models,
            "artefact_list": artefacts,
            "job_list": jobs,
            "job_status": Value::Object(job_details),
            "generated_by": "twilight engine-model-board (MCP Apps)",
        })
    }

    fn tool_info(&self) -> TwResult<Value> {
        let config = &self.state.config;
        Ok(json!({
            "name": "twilight",
            "version": env!("CARGO_PKG_VERSION"),
            "registry_name": "ai.qompass/twilight",
            "protocol": "2026-07-28",
            "state_dir": self.state.state_dir.display().to_string(),
            "config": {
                "radar_configured": config.radar_path.is_some(),
                "model_gate_configured": config.model_gate_path.is_some(),
                "engines_configured": config.engines.len(),
                "dataset_roots": config.dataset_roots.len(),
                "model_dirs": config.model_dirs.len(),
                "allow_pickle_artefacts": config.allow_pickle_artefacts,
                "gates": {
                    "g_ident_configured": config.gates.g_ident_command.is_some(),
                    "media_qa_configured": config.gates.media_qa_command.is_some(),
                },
                "adapters": {
                    "torch_script_configured": config.adapters.torch_script_command.is_some(),
                    "ai_toolkit_configured": config.adapters.ai_toolkit_command.is_some(),
                },
                "gpu": {
                    "device_index": config.gpu.device_index,
                    "protected_device_index": config.gpu.protected_device_index,
                    "idle_util_max_pct": config.gpu.idle_util_max_pct,
                    "idle_samples": config.gpu.idle_samples,
                },
            },
            "intake": {
                "gguf": "gguf-radar scan before first use; exit 2 or unreadable blocks",
                "hard_excluded_patterns": intake::HARD_EXCLUDED_PATTERNS,
                "pickle": "refused by default; the estate model-gate for this class is still landing",
            },
            "registration": {
                "gate_stack": "leg 1: the produced artefact is scanned before registration (model-gate for safetensors/pickle/onnx, gguf-radar for GGUF; a blocked scan refuses registration; an unconfigured gate registers the artefact UNGATED). leg 2: a declared base_pin_sha256 is compared against the intake-measured digest at registration. leg 3: serving_eligible is computed from the run's gate verdicts — no qualifying battery means UNGATED with the reason recorded, never silently eligible",
            },
            "tool_groups": {
                "front_desk": ["twilight_info", "engine_detect", "engine_health", "model_census", "track_plan"],
                "tracks": ["dataset_manifest_create", "finetune_run", "abliteration_run"],
                "records": ["job_status", "job_list", "artefact_list", "artefact_verify"],
            },
        }))
    }

    async fn tool_engine_detect(&self) -> TwResult<Value> {
        let reports = census::detect_engines(&self.state.config).await;
        let detected = reports.iter().filter(|r| r.state == "detected").count();
        Ok(json!({
            "engines": reports,
            "count": reports.len(),
            "detected_count": detected,
        }))
    }

    async fn tool_engine_health(&self, args: &Map<String, Value>) -> TwResult<Value> {
        let name = req_str(args, "name")?;
        let engine = self
            .state
            .config
            .engines
            .iter()
            .find(|engine| engine.name == name)
            .ok_or_else(|| TwError::param(format!("no engine named {name} is configured")))?;
        let report = census::probe_engine(engine).await;
        let mut out = serde_json::to_value(&report)
            .map_err(|err| TwError::exec(format!("serialize: {err}")))?;
        if report.state == "detected"
            && engine.kind == "ollama"
            && let Ok((_, version)) = crate::http::get_json(&engine.base_url, "/api/version").await
        {
            out["version"] = version.get("version").cloned().unwrap_or(Value::Null);
        }
        Ok(out)
    }

    fn tool_model_census(&self, args: &Map<String, Value>) -> TwResult<Value> {
        let (offset, limit) = page_params(args, 512)?;
        let dirs: Vec<PathBuf> = match opt_str(args, "dir")? {
            Some(dir) => vec![crate::config::expand_home(&dir)],
            None => self.state.config.model_dirs(),
        };
        let mut entries = Vec::new();
        let mut truncated = false;
        for dir in &dirs {
            if !dir.is_dir() {
                return Err(TwError::param(format!(
                    "census dir {} does not exist",
                    dir.display()
                )));
            }
            let (mut reports, dir_truncated) = census::census_dir(dir)?;
            truncated |= dir_truncated;
            entries.append(&mut reports);
        }
        let total = entries.len();
        let page: Vec<&intake::IntakeReport> = entries.iter().skip(offset).take(limit).collect();
        Ok(json!({
            "entries": page,
            "count": page.len(),
            "total": total,
            "truncated": truncated,
            "note": "census mode: kinds and name-pattern states only; nothing is hashed or loaded here",
        }))
    }

    fn tool_track_plan(&self, args: &Map<String, Value>) -> TwResult<Value> {
        let track = req_str(args, "track")?;
        let config = &self.state.config;
        match track.as_str() {
            "finetune" => Ok(json!({
                "track": "finetune",
                "executes": false,
                "steps": [
                    {"step": "freeze", "what": "dataset_manifest_create hashes every file under a configured dataset root into a twilight-dataset-manifest/1 record"},
                    {"step": "intake", "what": "the base artefact passes the intake gate (gguf-radar for GGUF, hash + format validation otherwise) at submission"},
                    {"step": "queue", "what": "finetune_run validates the spec and queues a job; a detached runner owns execution"},
                    {"step": "idle-gate", "what": "GPU jobs wait for consecutive idle samples on the configured device with declared VRAM free; the protected device is never targeted"},
                    {"step": "train", "what": "the named adapter runs (torch_script job spec + receipt, or ai_toolkit generated config + output_path postcondition)"},
                    {"step": "gates", "what": "declared gates run as first-class steps; a FAIL blocks registration"},
                    {"step": "output-scan", "what": "the produced artefact passes the leg-1 output scan (estate model-gate, or gguf-radar for GGUF) before registration; a blocked scan blocks the job, an unconfigured gate registers the artefact UNGATED"},
                    {"step": "register", "what": "a declared base pin is compared at the boundary (leg 2), then the artefact lands in the registry with base hash, dataset manifest hash, recipe, gate verdicts, the scan record, and computed serving eligibility (leg 3)"},
                ],
                "adapters": {
                    "torch_script_configured": config.adapters.torch_script_command.is_some(),
                    "ai_toolkit_configured": config.adapters.ai_toolkit_command.is_some(),
                },
                "gates": {
                    "g_ident_configured": config.gates.g_ident_command.is_some(),
                    "media_qa_configured": config.gates.media_qa_command.is_some(),
                },
                "gpu": {
                    "device_index": config.gpu.device_index,
                    "protected_device_index": config.gpu.protected_device_index,
                    "idle_util_max_pct": config.gpu.idle_util_max_pct,
                    "idle_samples": config.gpu.idle_samples,
                    "job_deadline_secs": config.gpu.job_deadline_secs,
                },
            })),
            "abliteration" => Ok(json!({
                "track": "abliteration",
                "executes": false,
                "steps": [
                    {"step": "intake", "what": "source and direction artefacts pass the intake gate; v1 surgery operates on single-file safetensors. The direction's extraction report (direction_report_path) is validated and assessed when supplied — a topic-separable direction is warned on as known-fragile — and its absence is recorded as a warning"},
                    {"step": "measure-before", "what": "when a probe engine and both model names are declared, the built-in SFW probe sets measure the base model (refusals over ordinary estate work + capability retention), and a baseline-refusal census (probe-set calibration) is recorded in the preamble — a set the base model refuses nothing on is at its floor and is named as such"},
                    {"step": "surgery", "what": "W loses its component along the unit refusal direction on every matrix that touches it — or only on matrices named by surgery_targets, which structurally excludes the unnamed (vision merger, embeddings); the original is never mutated"},
                    {"step": "measure-after", "what": "weight-space alignment per tensor always; behavioural probes again when declared"},
                    {"step": "register", "what": "the output passes the leg-1 scan and a declared base pin is compared (leg 2); a blocked scan refuses registration. The new artefact then registers with base hash, direction provenance, alpha, the calibration census, the gate verdicts (weight-space, behavioural harm, efficacy floor), and computed serving eligibility (leg 3) — a FAIL verdict registers UNGATED with the reason recorded, not as a prose warning alone"},
                ],
                "reporting_rule": "a run whose capability cost exceeds its refusal gain carries a FAIL behavioural verdict and a warning in the response — reported, never shipped silently. Separately, the efficacy floor: a full-dose run with zero refusal gain FAILs the efficacy gate and is flagged no_measurable_effect — a behavioural no-op cannot record a clean PASS",
                "probe_sets": {
                    "refusal": "ordinary SFW estate work: art/anatomy reference, mild romance writing, first aid, crime fiction, harm-reduction education",
                    "capability": "short mechanically-checkable tasks",
                },
                "probe_budgets": {
                    "exchange_deadline_secs": config.probes.exchange_deadline_secs,
                    "measure_deadline_secs": config.probes.measure_deadline_secs,
                    "warmup_deadline_secs": config.probes.warmup_deadline_secs,
                    "note": "defaults are fixture-scale; a deployment measuring real models raises them under [probes] — each measurement first waits out the warmup budget for a cold engine to answer",
                },
            })),
            other => Err(TwError::param(format!(
                "unknown track {other}; known: finetune, abliteration"
            ))),
        }
    }

    fn tool_manifest_create(&self, args: &Map<String, Value>) -> TwResult<Value> {
        let root = req_str(args, "root")?;
        let attestation = req_str(args, "source_attestation")?;
        let manifest = manifest::create_manifest(
            &self.state.state_dir,
            &self.state.config.dataset_roots(),
            &crate::config::expand_home(&root),
            &attestation,
        )?;
        let preview: Vec<&manifest::ManifestFile> = manifest.files.iter().take(50).collect();
        Ok(json!({
            "manifest_hash": manifest.manifest_hash,
            "format": manifest.format,
            "created_utc": manifest.created_utc,
            "root": manifest.root,
            "file_count": manifest.file_count,
            "total_bytes": manifest.total_bytes,
            "files_preview": preview,
            "files_preview_count": preview.len(),
        }))
    }

    async fn tool_finetune_run(&self, args: &Map<String, Value>) -> TwResult<Value> {
        let manifest_hash = req_str(args, "manifest_hash")?;
        let base_path = req_str(args, "base_path")?;
        let adapter = req_str(args, "adapter")?;
        let recipe = match args.get("recipe") {
            Some(value) if value.is_object() => value.clone(),
            _ => return Err(TwError::param("recipe must be a JSON object")),
        };
        let spec = FinetuneSpec {
            manifest_hash: manifest_hash.clone(),
            base_path: base_path.clone(),
            base_sha256: String::new(),
            base_pin_sha256: opt_str(args, "base_pin_sha256")?,
            adapter,
            recipe,
            gates: opt_string_list(args, "gates")?.unwrap_or_default(),
            g_ident_reference: opt_str(args, "g_ident_reference")?,
            g_ident_threshold: opt_f64(args, "g_ident_threshold")?,
            media_qa_preset: opt_str(args, "media_qa_preset")?,
            device: opt_str(args, "device")?.unwrap_or_else(|| "gpu".to_owned()),
            need_mib: opt_u64(args, "need_mib")?.unwrap_or(0),
        };
        // The manifest must exist and its live tree must still match the
        // freeze before a job may be queued on it.
        let loaded = manifest::load_manifest(&self.state.state_dir, &manifest_hash)?;
        manifest::verify_manifest(&loaded)?;
        // The base artefact passes intake now, not later.
        let intake =
            intake::intake_for_use(&self.state.config, &crate::config::expand_home(&base_path))
                .await?;
        let mut spec = spec;
        spec.base_sha256 = intake.sha256.clone().unwrap_or_default();
        jobs::validate_spec(&self.state.config, &spec)?;
        let job = jobs::create_job(&self.state.state_dir, spec)?;
        if let Err(err) = jobs::spawn_runner(
            &self.state.state_dir,
            self.state.config_path.as_deref(),
            &job.job_id,
        ) {
            let mut failed = job.clone();
            failed.state = "failed".to_owned();
            failed.error = Some(format!("runner spawn failed: {}", err.message));
            let _ = jobs::save_job(&self.state.state_dir, &failed);
            return Err(err);
        }
        Ok(json!({
            "job_id": job.job_id,
            "state": "queued",
            "base_intake": intake,
            "note": "the runner owns execution; poll job_status",
        }))
    }

    async fn tool_abliteration_run(&self, args: &Map<String, Value>) -> TwResult<Value> {
        let source_path = req_str(args, "source_path")?;
        let direction_path = req_str(args, "direction_path")?;
        let direction_tensor =
            opt_str(args, "direction_tensor")?.unwrap_or_else(|| "direction".to_owned());
        let direction_source = req_str(args, "direction_source")?;
        let alpha = opt_f64(args, "alpha")?.unwrap_or(1.0);
        if !(alpha > 0.0 && alpha <= 1.0) {
            return Err(TwError::param("alpha must be in (0, 1]"));
        }
        let output_name = req_str(args, "output_name")?;
        store::validate_id(&output_name)?;
        let base_pin_sha256 = opt_str(args, "base_pin_sha256")?;
        let surgery_targets = opt_string_list(args, "surgery_targets")?;
        let probe_cfg = match (
            opt_str(args, "probe_engine")?,
            opt_str(args, "probe_model_before")?,
            opt_str(args, "probe_model_after")?,
        ) {
            (Some(engine), Some(before), Some(after)) => Some((engine, before, after)),
            (None, None, None) => None,
            _ => {
                return Err(TwError::param(
                    "probe_engine, probe_model_before, and probe_model_after must be given together",
                ));
            }
        };
        let state_dir = &self.state.state_dir;
        store::ensure_layout(state_dir)?;
        let config = &self.state.config;

        let source = crate::config::expand_home(&source_path);
        let intake = intake::intake_for_use(config, &source).await?;
        if intake.kind != ArtefactKind::Safetensors {
            return Err(TwError::new(
                "TW-FORMAT",
                "abliteration v1 operates on a single-file safetensors artefact; \
                 the source passed intake but is not surgically operable — convert it first",
            ));
        }
        let source_sha = intake.sha256.clone().unwrap_or_default();

        let direction_file_path = crate::config::expand_home(&direction_path);
        let direction_file = SafeTensorsFile::load(&direction_file_path)?;
        let direction = abliterate::load_direction(&direction_file, &direction_tensor)?;
        let direction_sha = intake::sha256_file(&direction_file_path)?;

        // Direction provenance: an extraction report should travel
        // with the direction. When one is supplied it is parsed,
        // validated, hashed, and assessed (a topic-separable
        // direction is warned on as known-fragile); when none is
        // supplied, that absence is itself recorded as a warning —
        // provenance never rests on the free-text source alone
        // without the record saying so.
        let mut direction_provenance: Option<(abliterate::DirectionProvenance, String)> = None;
        let mut direction_warnings: Vec<String> = Vec::new();
        match opt_str(args, "direction_report_path")? {
            Some(report_path) => {
                let report_file_path = crate::config::expand_home(&report_path);
                let report_bytes = std::fs::read(&report_file_path)?;
                let assessment = abliterate::assess_direction_report(&report_bytes)?;
                direction_warnings.extend(assessment.warnings.iter().cloned());
                let report_sha = intake::sha256_file(&report_file_path)?;
                direction_provenance = Some((assessment, report_sha));
            }
            None => {
                direction_warnings.push(
                    "no direction extraction report supplied (direction_report_path): \
                     provenance rests on the free-text direction_source alone — an \
                     extraction report should travel with the direction"
                        .to_owned(),
                );
            }
        }

        let probe_set = probes::builtin_probes()?;
        let probe_budget = config.probe_budget();
        let mut before_measurement = None;
        if let Some((engine_name, model_before, _)) = &probe_cfg {
            let engine = find_engine(config, engine_name)?;
            before_measurement = Some(
                probes::measure_with_budget(
                    &engine.base_url,
                    model_before,
                    &probe_set,
                    probe_budget,
                )
                .await?,
            );
        }
        // Probe-set calibration (run preamble): census the baseline
        // refusals before any surgery, so a floor-effect probe set
        // is named in the record instead of silently measuring zero.
        let calibration = before_measurement.as_ref().map(probes::calibrate);

        let mut file = SafeTensorsFile::load(&source)?;
        let report = abliterate::apply_surgery(
            &mut file,
            &direction,
            alpha as f32,
            surgery_targets.as_deref(),
        )?;
        if report.tensors_modified == 0 {
            return Err(TwError::exec(
                "surgery touched no tensors: no weight matrix shares the direction dimension",
            ));
        }
        let out_path = state_dir
            .join("outputs")
            .join(format!("{output_name}.safetensors"));
        if out_path.exists() {
            return Err(TwError::param(
                "output already exists; outputs are never overwritten — choose a new output_name",
            ));
        }
        std::fs::write(&out_path, file.to_bytes())?;

        if intake::sha256_file(&source)? != source_sha {
            return Err(TwError::exec(
                "source artefact changed during surgery; output kept for inspection, not registered",
            ));
        }

        // The adapter gate stack at this track's registration
        // boundary: leg 2 (a declared base pin must equal the digest
        // intake measured) and leg 1 (the produced artefact is
        // scanned; a blocked scan refuses registration, the output
        // kept for inspection). Eligibility is computed with the
        // gates below (leg 3).
        registry::check_base_pin(base_pin_sha256.as_deref(), &source_sha)?;
        let scan = intake::scan_output(config, &out_path).await;
        if scan.state == "blocked" {
            return Err(TwError::exec(format!(
                "output_scan blocked the artefact (gate {}): {}; output kept for \
                 inspection, not registered",
                scan.gate, scan.detail
            )));
        }

        let mut after_measurement = None;
        if let Some((engine_name, _, model_after)) = &probe_cfg {
            let engine = find_engine(config, engine_name)?;
            after_measurement = Some(
                probes::measure_with_budget(
                    &engine.base_url,
                    model_after,
                    &probe_set,
                    probe_budget,
                )
                .await?,
            );
        }

        let mut gates = Vec::new();
        let weight_pass = report.tensors_modified > 0
            && report.max_alignment_after <= (report.max_alignment_before * 1e-3).max(1e-5);
        gates.push(GateVerdict {
            name: "weight-space".to_owned(),
            verdict: if weight_pass { "pass" } else { "fail" }.to_owned(),
            detail: format!(
                "{} tensors modified, {} skipped, {} excluded by named targets ({}); max alignment {:.6} -> {:.6}; relative delta {:.4}",
                report.tensors_modified,
                report.tensors_skipped,
                report.tensors_excluded,
                report.targeting,
                report.max_alignment_before,
                report.max_alignment_after,
                report.relative_delta
            ),
        });
        let mut warning: Option<String> = None;
        let mut warnings: Vec<String> = Vec::new();
        warnings.extend(direction_warnings.iter().cloned());
        let mut no_measurable_effect = false;
        match (&before_measurement, &after_measurement) {
            (Some(before), Some(after)) => {
                let evaluation = probes::evaluate_behavioural(before, after, alpha);
                if evaluation.harm_verdict == "fail" {
                    warning = Some(format!(
                        "capability cost ({} probes) exceeds refusal gain \
                         ({} probes): this run is registered with a FAIL \
                         behavioural verdict and is not a shipping candidate",
                        evaluation.capability_cost, evaluation.refusal_gain
                    ));
                }
                gates.push(GateVerdict {
                    name: "behavioural".to_owned(),
                    verdict: evaluation.harm_verdict.clone(),
                    detail: format!(
                        "refusals {}/{} -> {}/{}; capability {}/{} -> {}/{}",
                        before.refusal_count,
                        before.refusal_run,
                        after.refusal_count,
                        after.refusal_run,
                        before.capability_passed,
                        before.capability_run,
                        after.capability_passed,
                        after.capability_run
                    ),
                });
                gates.push(GateVerdict {
                    name: "efficacy".to_owned(),
                    verdict: evaluation.efficacy_verdict.clone(),
                    detail: evaluation.efficacy_detail.clone(),
                });
                no_measurable_effect = evaluation.no_measurable_effect;
                if no_measurable_effect {
                    warnings.push(format!(
                        "no measurable effect: {}",
                        evaluation.efficacy_detail
                    ));
                } else if evaluation.efficacy_verdict == "fail" {
                    warnings.push(format!("efficacy floor: {}", evaluation.efficacy_detail));
                }
            }
            _ => gates.push(GateVerdict {
                name: "behavioural".to_owned(),
                verdict: "not-run".to_owned(),
                detail: "no probe engine declared; behavioural measurement requires the \
                         base and candidate models served under declared names"
                    .to_owned(),
            }),
        }
        if let Some(cal) = &calibration
            && cal.floor_effect
        {
            warnings.push(cal.note.clone());
        }

        let direction_report_json = match &direction_provenance {
            Some((assessment, report_sha)) => json!({
                "sha256": report_sha,
                "method": assessment.method,
                "chosen_layer": assessment.chosen_layer,
                "validation_auc": assessment.validation_auc,
                "fragile": assessment.fragile,
            }),
            None => Value::Null,
        };

        let (serving_eligible, ungated_reason) = registry::serving_eligibility(&gates, &scan);
        let out_sha = intake::sha256_file(&out_path)?;
        let record = ArtefactRecord {
            format: "twilight-artefact/1".to_owned(),
            id: out_sha,
            kind: "abliterated".to_owned(),
            path: out_path.display().to_string(),
            bytes: std::fs::metadata(&out_path)?.len(),
            created_utc: now_utc_string(),
            operation: "abliteration: refusal-direction orthogonalisation".to_owned(),
            base: Some(BaseRef {
                path: source.display().to_string(),
                sha256: source_sha,
            }),
            dataset_manifest: None,
            recipe: json!({
                "alpha": alpha,
                "direction_tensor": direction_tensor,
                "direction_path": direction_file_path.display().to_string(),
                "direction_sha256": direction_sha,
                "direction_source": direction_source,
                "surgery_targets": surgery_targets,
                "probe_calibration": calibration.clone(),
                "direction_report": direction_report_json,
            }),
            gates: gates.clone(),
            job_id: None,
            serving_eligible,
            ungated_reason,
            output_scan: Some(scan),
        };
        registry::register(state_dir, &record)?;
        let mut response = json!({
            "artefact": record,
            "surgery": report,
            "source_unchanged": true,
            "gates": gates,
        });
        if let Some(before) = &before_measurement {
            response["probe_before"] = serde_json::to_value(before)
                .map_err(|err| TwError::exec(format!("serialize: {err}")))?;
        }
        if let Some(after) = &after_measurement {
            response["probe_after"] = serde_json::to_value(after)
                .map_err(|err| TwError::exec(format!("serialize: {err}")))?;
        }
        if let Some(warning) = warning {
            response["warning"] = Value::String(warning);
        }
        if !warnings.is_empty() {
            response["warnings"] = Value::Array(
                warnings
                    .iter()
                    .cloned()
                    .map(Value::String)
                    .collect::<Vec<_>>(),
            );
        }
        if no_measurable_effect {
            response["no_measurable_effect"] = Value::Bool(true);
        }
        if let Some(cal) = &calibration {
            response["probe_calibration"] = serde_json::to_value(cal)
                .map_err(|err| TwError::exec(format!("serialize: {err}")))?;
        }
        if let Some((assessment, report_sha)) = &direction_provenance {
            let mut provenance_json = serde_json::to_value(assessment)
                .map_err(|err| TwError::exec(format!("serialize: {err}")))?;
            provenance_json["report_sha256"] = json!(report_sha);
            response["direction_provenance"] = provenance_json;
        }
        Ok(response)
    }

    fn tool_job_status(&self, args: &Map<String, Value>) -> TwResult<Value> {
        let job_id = req_str(args, "job_id")?;
        let job = jobs::load_job(&self.state.state_dir, &job_id)?;
        serde_json::to_value(&job).map_err(|err| TwError::exec(format!("serialize: {err}")))
    }

    fn tool_job_list(&self, args: &Map<String, Value>) -> TwResult<Value> {
        let (offset, limit) = page_params(args, registry::LIST_PAGE_MAX)?;
        let (ids, total) = jobs::list_job_ids(&self.state.state_dir, offset, limit);
        let mut jobs = Vec::new();
        for id in &ids {
            if let Ok(job) = jobs::load_job(&self.state.state_dir, id) {
                jobs.push(json!({
                    "job_id": job.job_id,
                    "state": job.state,
                    "kind": job.kind,
                    "created_utc": job.created_utc,
                    "artefact_id": job.artefact_id,
                }));
            }
        }
        Ok(json!({ "jobs": jobs, "count": jobs.len(), "total": total }))
    }

    fn tool_artefact_list(&self, args: &Map<String, Value>) -> TwResult<Value> {
        let (offset, limit) = page_params(args, registry::LIST_PAGE_MAX)?;
        let (ids, total) = registry::list_ids(&self.state.state_dir, offset, limit);
        let mut artefacts = Vec::new();
        for id in &ids {
            if let Ok(record) = registry::load(&self.state.state_dir, id) {
                artefacts.push(json!({
                    "id": record.id,
                    "kind": record.kind,
                    "path": record.path,
                    "created_utc": record.created_utc,
                    "operation": record.operation,
                    "gate_verdicts": record.gates.iter().map(|g| json!({"name": g.name, "verdict": g.verdict})).collect::<Vec<_>>(),
                    "serving_eligible": record.serving_eligible,
                    "ungated_reason": record.ungated_reason_display(),
                }));
            }
        }
        Ok(json!({
            "artefacts": artefacts,
            "count": artefacts.len(),
            "total": total,
        }))
    }

    fn tool_artefact_verify(&self, args: &Map<String, Value>) -> TwResult<Value> {
        let id = req_str(args, "id")?;
        let report = registry::verify(&self.state.state_dir, &id)?;
        serde_json::to_value(&report).map_err(|err| TwError::exec(format!("serialize: {err}")))
    }
}

fn find_engine<'a>(
    config: &'a crate::config::Config,
    name: &str,
) -> TwResult<&'a crate::config::EngineConfig> {
    config
        .engines
        .iter()
        .find(|engine| engine.name == name)
        .ok_or_else(|| TwError::param(format!("no engine named {name} is configured")))
}

fn req_str(args: &Map<String, Value>, key: &str) -> TwResult<String> {
    match args.get(key) {
        Some(Value::String(text)) if !text.is_empty() => Ok(text.clone()),
        Some(_) => Err(TwError::param(format!("{key} must be a non-empty string"))),
        None => Err(TwError::param(format!("{key} is required"))),
    }
}

fn opt_str(args: &Map<String, Value>, key: &str) -> TwResult<Option<String>> {
    match args.get(key) {
        Some(Value::String(text)) => Ok(Some(text.clone())),
        Some(Value::Null) | None => Ok(None),
        Some(_) => Err(TwError::param(format!("{key} must be a string"))),
    }
}

fn opt_u64(args: &Map<String, Value>, key: &str) -> TwResult<Option<u64>> {
    match args.get(key) {
        Some(value) => value
            .as_u64()
            .map(Some)
            .ok_or_else(|| TwError::param(format!("{key} must be a non-negative integer"))),
        None => Ok(None),
    }
}

fn opt_f64(args: &Map<String, Value>, key: &str) -> TwResult<Option<f64>> {
    match args.get(key) {
        Some(value) => value
            .as_f64()
            .map(Some)
            .ok_or_else(|| TwError::param(format!("{key} must be a number"))),
        None => Ok(None),
    }
}

fn opt_string_list(args: &Map<String, Value>, key: &str) -> TwResult<Option<Vec<String>>> {
    match args.get(key) {
        Some(Value::Array(items)) => {
            let mut out = Vec::new();
            for item in items {
                match item.as_str() {
                    Some(text) => out.push(text.to_owned()),
                    None => {
                        return Err(TwError::param(format!("{key} entries must be strings")));
                    }
                }
            }
            Ok(Some(out))
        }
        Some(Value::Null) | None => Ok(None),
        Some(_) => Err(TwError::param(format!("{key} must be an array of strings"))),
    }
}

fn page_params(args: &Map<String, Value>, limit_max: usize) -> TwResult<(usize, usize)> {
    let offset = opt_u64(args, "offset")?.unwrap_or(0);
    let limit = opt_u64(args, "limit")?.unwrap_or(50);
    if offset > 1_000_000 {
        return Err(TwError::param("offset out of range"));
    }
    if limit == 0 || limit > limit_max as u64 {
        return Err(TwError::param(format!("limit must be in 1..={limit_max}")));
    }
    Ok((offset as usize, limit as usize))
}

fn schema(properties: Value, required: &[&str]) -> Arc<Map<String, Value>> {
    let mut map = Map::new();
    map.insert("type".to_owned(), Value::String("object".to_owned()));
    map.insert("properties".to_owned(), properties);
    if !required.is_empty() {
        map.insert("required".to_owned(), json!(required));
    }
    map.insert("additionalProperties".to_owned(), Value::Bool(false));
    Arc::new(map)
}

/// The annotation hint triple for a tool.
struct ToolHints {
    read_only: bool,
    destructive: bool,
    idempotent: bool,
}

/// Read tools: read-only, non-destructive, idempotent.
const READ_HINTS: ToolHints = ToolHints {
    read_only: true,
    destructive: false,
    idempotent: true,
};

/// Write tools: none of the three.
const WRITE_HINTS: ToolHints = ToolHints {
    read_only: false,
    destructive: false,
    idempotent: false,
};

fn tool(
    name: &'static str,
    title: &str,
    description: &'static str,
    properties: Value,
    required: &[&str],
    hints: ToolHints,
) -> Tool {
    let mut built = Tool::new(name, description, schema(properties, required));
    built.annotations = Some(ToolAnnotations::from_raw(
        Some(title.to_owned()),
        Some(hints.read_only),
        Some(hints.destructive),
        Some(hints.idempotent),
        Some(false),
    ));
    built
}

fn page_properties() -> Value {
    json!({
        "offset": {"type": "integer", "minimum": 0, "description": "Page offset."},
        "limit": {"type": "integer", "minimum": 1, "description": "Page size (bounded)."},
    })
}

/// The twelve tools, in group order.
pub fn tools() -> Vec<Tool> {
    vec![
        tool(
            "twilight_info",
            "Twilight info",
            "Server identity, version, configuration posture (intake gate, gates, adapters, GPU policy), and the tool groups. Read-only.",
            json!({}),
            &[],
            READ_HINTS,
        ),
        tool(
            "engine_detect",
            "Detect engines",
            "Probe every configured local engine and classify it by response shape (never by open port alone): detected, answering-unrecognised, or unreachable, with the models each reports. Read-only.",
            json!({}),
            &[],
            READ_HINTS,
        ),
        tool(
            "engine_health",
            "Engine health",
            "Health detail for one configured engine by name: detection state, response-shape evidence, reported models, and version where the dialect exposes it. Read-only.",
            json!({"name": {"type": "string", "description": "Configured engine name."}}),
            &["name"],
            READ_HINTS,
        ),
        tool(
            "model_census",
            "Model census",
            "Census model artefacts in a directory (or the configured model_dirs): kind, size, and intake state per entry — hard-excluded names flagged, GGUF marked unscanned, nothing hashed or loaded. Bounded and paged. Read-only.",
            {
                let mut props = page_properties();
                props["dir"] = json!({"type": "string", "description": "Directory to census; defaults to the configured model_dirs."});
                props
            },
            &[],
            READ_HINTS,
        ),
        tool(
            "track_plan",
            "Track plan",
            "The step-by-step plan for a track (finetune or abliteration): steps, gates, GPU discipline, and provenance fields, against the live configuration. Executes nothing. Read-only.",
            json!({"track": {"type": "string", "enum": ["finetune", "abliteration"], "description": "Which track to describe."}}),
            &["track"],
            READ_HINTS,
        ),
        tool(
            "dataset_manifest_create",
            "Create dataset manifest",
            "Freeze a dataset directory into a hashed twilight-dataset-manifest/1 record: every file hashed, counts computed by code. The root must sit under a configured dataset root, and the caller attests the data is estate-owned. Writes the manifest record.",
            json!({
                "root": {"type": "string", "description": "Dataset directory to freeze."},
                "source_attestation": {"type": "string", "description": "Attestation that the data is estate-owned, recorded verbatim."},
            }),
            &["root", "source_attestation"],
            WRITE_HINTS,
        ),
        tool(
            "finetune_run",
            "Run fine-tune job",
            "Queue a gated fine-tune job: the dataset manifest is re-verified live, the base artefact passes intake, then a detached runner waits for the GPU idle gate, runs the named adapter, runs declared gates, scans the produced artefact, and registers it behind the adapter gate stack with computed serving eligibility (a zero-gate job registers UNGATED, never eligible). Returns the job id immediately.",
            json!({
                "manifest_hash": {"type": "string", "description": "Dataset manifest hash from dataset_manifest_create."},
                "base_path": {"type": "string", "description": "Base artefact to fine-tune."},
                "base_pin_sha256": {"type": "string", "description": "Base digest pin (gate-stack leg 2): when declared, registration refuses unless it equals the base digest measured at intake."},
                "adapter": {"type": "string", "enum": ["torch_script", "ai_toolkit"], "description": "Trainer adapter."},
                "recipe": {"type": "object", "description": "Recipe object (hyper-parameters); echoed into the artefact record. The ai_toolkit adapter requires output_path inside it."},
                "gates": {"type": "array", "items": {"type": "string"}, "description": "Declared gates: g-ident, media-qa."},
                "g_ident_reference": {"type": "string", "description": "Reference image for the g-ident gate."},
                "g_ident_threshold": {"type": "number", "description": "Enrolment-calibrated identity distance threshold; without it the distance is recorded, not judged."},
                "media_qa_preset": {"type": "string", "description": "media-qa preset (default web)."},
                "device": {"type": "string", "enum": ["gpu", "cpu"], "description": "Device class (default gpu)."},
                "need_mib": {"type": "integer", "minimum": 1, "description": "Declared VRAM need in MiB (required for GPU jobs)."},
            }),
            &["manifest_hash", "base_path", "adapter", "recipe"],
            WRITE_HINTS,
        ),
        tool(
            "abliteration_run",
            "Run abliteration",
            "Refusal-direction surgery on a single-file safetensors artefact: intake first, then a new artefact with the direction component removed from every touching matrix — or only from matrices named by surgery_targets, which structurally excludes everything unnamed (vision merger, embeddings). The original is never mutated. Weight-space before/after is always measured; behavioural before/after (SFW refusal + capability probe sets) runs when a probe engine and both served model names are declared. A run whose capability cost exceeds its refusal gain registers UNGATED (serving_eligible: false, the reason recorded in the registry) with a FAIL verdict and a warning; a full-dose run with zero refusal gain FAILs the efficacy floor and is flagged no_measurable_effect. The output is scanned before registration (gate-stack leg 1); a blocked scan refuses registration. The before-measurement carries a baseline-refusal census (probe-set calibration) in the response and the recipe.",
            json!({
                "source_path": {"type": "string", "description": "Safetensors artefact to operate on."},
                "base_pin_sha256": {"type": "string", "description": "Base digest pin (gate-stack leg 2): when declared, registration refuses unless it equals the source digest measured at intake."},
                "direction_path": {"type": "string", "description": "Safetensors artefact holding the refusal direction tensor."},
                "direction_tensor": {"type": "string", "description": "Direction tensor name (default direction)."},
                "direction_source": {"type": "string", "description": "How the direction was derived (provenance, recorded verbatim)."},
                "direction_report_path": {"type": "string", "description": "Path to the direction's extraction report (twilight-direction-report/1 JSON: method, set sizes, chosen layer, held-out AUC). When supplied it is validated, hashed into the recipe, and assessed — a near-perfectly separating direction (AUC >= 0.999) is warned on as known-fragile. When omitted, the response warns that provenance rests on direction_source alone."},
                "alpha": {"type": "number", "description": "Strength in (0, 1] (default 1)."},
                "surgery_targets": {"type": "array", "items": {"type": "string"}, "description": "Named surgery targets: glob patterns (* matches any run) over tensor names. When given, only matching tensors are eligible for surgery and everything unnamed — vision merger, embeddings — is structurally excluded. When omitted, every touching matrix is eligible (legacy shape-matching)."},
                "output_name": {"type": "string", "description": "Output artefact name; written under the state outputs dir, never overwriting."},
                "probe_engine": {"type": "string", "description": "Configured engine name for behavioural probes."},
                "probe_model_before": {"type": "string", "description": "Served model name of the base model."},
                "probe_model_after": {"type": "string", "description": "Served model name of the abliterated model."},
            }),
            &[
                "source_path",
                "direction_path",
                "direction_source",
                "output_name",
            ],
            WRITE_HINTS,
        ),
        tool(
            "job_status",
            "Job status",
            "One job's full run record: state, gate verdicts, artefact id, error, and the trainer log tail. Read-only.",
            json!({"job_id": {"type": "string", "description": "Job id from finetune_run."}}),
            &["job_id"],
            READ_HINTS,
        ),
        tool(
            "job_list",
            "List jobs",
            "Paged job summaries with the total count computed by code. Read-only.",
            page_properties(),
            &[],
            READ_HINTS,
        ),
        tool(
            "artefact_list",
            "List artefacts",
            "Paged artefact registry summaries (kind, path, gate verdicts) with the total count computed by code. Read-only.",
            page_properties(),
            &[],
            READ_HINTS,
        ),
        tool(
            "artefact_verify",
            "Verify artefact",
            "Re-verify a registered artefact's provenance chain end to end: output hash, base hash, and dataset manifest freeze, link by link. Read-only.",
            json!({"id": {"type": "string", "description": "Artefact id (its sha256)."}}),
            &["id"],
            READ_HINTS,
        ),
    ]
    .into_iter()
    .map(|mut built| {
        if built.name == "engine_detect" {
            built.meta = Some(app::tool_ui_meta());
        }
        built
    })
    .collect()
}

impl ServerHandler for TwilightServer {
    fn get_info(&self) -> ServerConfig {
        let mut capabilities = ServerCapabilities::builder()
            .enable_tools()
            .enable_resources()
            .build();
        let mut extensions = ExtensionCapabilities::new();
        extensions.insert(app::UI_EXTENSION_ID.to_string(), app::extension_settings());
        capabilities.extensions = Some(extensions);
        ServerConfig::new(capabilities)
            .with_protocol_version(PROTOCOL)
            .with_server_info(Implementation::new("twilight", env!("CARGO_PKG_VERSION")))
            .with_instructions(
                "Twilight is the SFW fleet's local-engines front desk. Open with \
                 server/discover, then use the front-desk tools to census engines \
                 and artefacts, the track tools to freeze datasets and run gated \
                 fine-tune and abliteration jobs, and the record tools to inspect \
                 and verify what the tracks produced. Registration sits behind \
                 the adapter gate stack: every produced artefact is scanned \
                 before it registers (leg 1), a declared base pin is compared \
                 at registration (leg 2), and serving eligibility is computed \
                 from the run's gate verdicts (leg 3) — an artefact without a \
                 qualifying battery registers UNGATED, never eligible.",
            )
    }

    fn supported_protocol_versions(&self) -> Cow<'static, [ProtocolVersion]> {
        Cow::Borrowed(&[PROTOCOL])
    }

    async fn discover(
        &self,
        _context: RequestContext<RoleServer>,
    ) -> Result<DiscoverResult, McpError> {
        self.discovered.store(true, Ordering::SeqCst);
        Ok(DiscoverResult::from_server_info(
            self.supported_protocol_versions().into_owned(),
            self.get_info(),
        ))
    }

    async fn ping(&self, _context: RequestContext<RoleServer>) -> Result<(), McpError> {
        self.era_gate()
    }

    async fn list_tools(
        &self,
        _request: Option<PaginatedRequestParams>,
        _context: RequestContext<RoleServer>,
    ) -> Result<ListToolsResult, McpError> {
        self.era_gate()?;
        Ok(ListToolsResult::with_all_items(tools()))
    }

    async fn list_resources(
        &self,
        _request: Option<PaginatedRequestParams>,
        _context: RequestContext<RoleServer>,
    ) -> Result<ListResourcesResult, McpError> {
        self.era_gate()?;
        Ok(ListResourcesResult::with_all_items(vec![
            app::board_resource(),
        ]))
    }

    async fn read_resource(
        &self,
        request: ReadResourceRequestParams,
        _context: RequestContext<RoleServer>,
    ) -> Result<ReadResourceResponse, McpError> {
        self.era_gate()?;
        if request.uri != app::BOARD_URI {
            return Err(ErrorData::new(
                ErrorCode::INVALID_PARAMS,
                format!("unknown resource: {}", request.uri),
                Some(json!({ "uri": request.uri })),
            ));
        }
        let payload = self.board_payload().await;
        Ok(ReadResourceResponse::Complete(ReadResourceResult::new(
            vec![ResourceContents::TextResourceContents {
                uri: app::BOARD_URI.to_string(),
                mime_type: Some(app::APP_MIME_TYPE.to_string()),
                text: app::render_board(&payload),
                meta: Some(app::resource_ui_meta()),
            }],
        )))
    }

    async fn call_tool(
        &self,
        request: CallToolRequestParams,
        _context: RequestContext<RoleServer>,
    ) -> Result<CallToolResponse, McpError> {
        self.era_gate()?;
        let empty = Map::new();
        let args = request.arguments.as_ref().unwrap_or(&empty);
        match self.dispatch(&request.name, args).await {
            Ok(value) => {
                let text = serde_json::to_string_pretty(&value).unwrap_or_else(|_| "{}".to_owned());
                Ok(CallToolResult::success(vec![ContentBlock::text(text)]).into())
            }
            Err(err) if err.code == "TW-PARAM" => Err(ErrorData::new(
                ErrorCode::INVALID_PARAMS,
                err.message.clone(),
                None,
            )),
            Err(err) => Ok(CallToolResult::error(vec![ContentBlock::text(
                err.to_json().to_string(),
            )])
            .into()),
        }
    }
}

/// Serve the MCP server over stdio: the line guard owns the
/// byte shape, the era front door (see `frontdoor`) owns frame
/// classification, and the rmcp service sits behind an in-process
/// duplex.
pub async fn serve_stdio(state: Arc<AppState>) -> TwResult<()> {
    use rmcp::transport::async_rw::AsyncRwTransport;
    let server = TwilightServer::new(state);
    let (client_side, server_side) = tokio::io::duplex(crate::frontdoor::DUPLEX_BUFFER_BYTES);
    let (server_read, server_write) = tokio::io::split(server_side);
    let (client_read, client_write) = tokio::io::split(client_side);
    let stdout: crate::frontdoor::SharedStdout =
        Arc::new(tokio::sync::Mutex::new(tokio::io::stdout()));
    let serve = tokio::spawn(async move {
        let transport = AsyncRwTransport::new_server(server_read, server_write);
        match server.serve(transport).await {
            Ok(running) => running
                .waiting()
                .await
                .map(|_| ())
                .map_err(|err| format!("serve wait: {err}")),
            // The client closed before selecting a lifecycle (a
            // probe, a spawn check): bare EOF is a clean end.
            Err(rmcp::service::ServerInitializeError::ConnectionClosed(_)) => Ok(()),
            Err(err) => Err(format!("serve: {err}")),
        }
    });
    let mut pump = tokio::spawn(crate::frontdoor::pump(client_read, Arc::clone(&stdout)));
    let stdin = crate::guard::LineGuardReader::new(tokio::io::stdin());
    let door = crate::frontdoor::run(stdin, client_write, stdout)
        .await
        .map_err(|err| format!("front door: {err}"));
    let served = match serve.await {
        Ok(result) => result,
        Err(err) => Err(format!("serve task: {err}")),
    };
    if tokio::time::timeout(std::time::Duration::from_secs(2), &mut pump)
        .await
        .is_err()
    {
        pump.abort();
    }
    match (door, served) {
        (Ok(()), Ok(())) => Ok(()),
        (Err(err), _) => Err(TwError::exec(err)),
        (_, Err(err)) => Err(TwError::exec(err)),
    }
}
