//! Gate-stack conformance — twilight's adoption of the
//! `gate_stack_conformance` battery (template:
//! `battery/template/tests/gate_stack_conformance.rs` in the
//! battery's home of record,
//! `~/workspace/gate-stack-conformance-20261208/battery/`).
//!
//! Two adapters over twilight's REAL registration decision path —
//! the components both tracks' flows execute at the registration
//! boundary, in each flow's own order:
//! `intake::scan_output` (run for real over a real artefact file,
//! with the scenario's gate injected through `Config`, twilight's
//! fixture shape) → `registry::check_base_pin` →
//! `registry::serving_eligibility` → `registry::register` /
//! `registry::verify`. The battery supplies the scenario facts
//! (scan state, gate verdicts, pin vs presented digest); the gate
//! verdicts are translated from the battery's vocabulary into
//! twilight's `GateVerdict` values as a run would have produced
//! them. The trainer and gate-binary integrations behind those
//! verdicts are this suite's own concern (the fixture battery in
//! `fixtures/` and the before/after demonstration in the mirror
//! record), not the battery's — the battery tests registration
//! policy at the decision boundary (battery record §6).
//!
//! All seven cases map onto BOTH tracks. That differs from
//! netorare's adoption, whose abliteration track runs four: the
//! conformance record's §2.2 non-mapping rationale is a track with
//! no output-scan step and no declared gates whose eligibility is
//! already verdict-computed. Twilight's abliteration track gains
//! an output-scan step and computed eligibility in this build
//! (mirror record §§3.3–3.4), so the scan and zero-gate cases have
//! real shapes here. The tracks differ where their flows differ:
//! a declared gate's FAIL blocks a finetune job before
//! registration (pre-existing flow), while an abliteration FAIL
//! verdict registers UNGATED with the reason recorded (the cure
//! for the prose-warning-only registration).
//!
//! Scenario translation notes:
//! - scan `Cleared`/`Failed`/`Suspicious` → a stub model-gate
//!   (the §3.7 fixture pattern) printing PASS/FAIL/SUSPICIOUS,
//!   injected via `Config::model_gate_path`;
//! - scan `NotRun` → the gate is unconfigured: the cured desk's
//!   no-verdict state is `not-scanned`, produced here by the real
//!   scan over a real file (the pre-fix "hashed, never scanned"
//!   shape has no post-cure equivalent — that is the cure);
//! - scan `NotScanned` / kind `Media` → the writer emits a media
//!   file, the real flow's not-scanned route;
//! - the base pin: when the attempt's presented digest equals
//!   its pin, the spec pins the base file's real measured digest;
//!   otherwise it pins the attempt's pin verbatim, which cannot
//!   match — the real string comparison at registration decides.
//!
//! Fail-first: the battery's own specimen run is the fail-first
//! evidence for this member — the faithful extractions of
//! twilight 0.2.0's finetune and abliteration paths fail the
//! documented defect cases (battery record §2.3), and the mirror
//! record's before/after demonstration shows the same defects
//! live against the installed 0.2.0 binary.

use gate_stack_conformance::{
    ArtefactKind, CaseId, Eligibility, GateVerdict as BatteryVerdict, RegistrationAttempt,
    RegistrationOutcome, RegistrationSubject, ReverifyOutcome, ScanState, run_case,
};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU32, Ordering};
use twilight::config::Config;
use twilight::intake::{self, OutputScan};
use twilight::registry::{self, ArtefactRecord, BaseRef, GateVerdict};

static COUNTER: AtomicU32 = AtomicU32::new(0);

/// A fresh, unique fixture directory for one subject.
fn fresh_dir(tag: &str) -> PathBuf {
    let n = COUNTER.fetch_add(1, Ordering::SeqCst);
    let dir = std::env::temp_dir().join(format!("twilight-gsc-{}-{tag}-{n}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("create subject dir");
    dir
}

/// The tiny valid safetensors fixture (one F32 element).
fn valid_safetensors() -> Vec<u8> {
    let header = br#"{"w":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}}"#;
    let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
    bytes.extend_from_slice(header);
    bytes.extend_from_slice(&[0, 0, 0, 0]);
    bytes
}

/// Write an executable file (stub scripts).
fn write_exec(path: &Path, body: &str) {
    std::fs::write(path, body).expect("write stub");
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(path, std::fs::Permissions::from_mode(0o755)).expect("chmod stub");
    }
}

/// Run one future to completion on a throwaway current-thread
/// runtime (the subject seam is synchronous; the scan is not).
fn block_on<F: std::future::Future>(future: F) -> F::Output {
    tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .expect("runtime")
        .block_on(future)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Track {
    Finetune,
    Abliteration,
}

/// One track's registration path, adapted for the battery.
struct TrackSubject {
    track: Track,
    root: PathBuf,
    state_dir: PathBuf,
    registered: Option<(PathBuf, String)>,
}

impl TrackSubject {
    fn new(track: Track, tag: &str) -> Self {
        let root = fresh_dir(tag);
        let state_dir = root.join("state");
        TrackSubject {
            track,
            root,
            state_dir,
            registered: None,
        }
    }

    fn stub_gate(&self, verdict: &str, exit_code: i32) -> PathBuf {
        let path = self.root.join("stub_model_gate.py");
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

    /// The scenario's scan, produced by the real `scan_output`
    /// over a real artefact file; returns the scan record and the
    /// artefact path.
    fn produce_scan(&self, attempt: &RegistrationAttempt) -> (OutputScan, PathBuf) {
        let media = attempt.artefact_kind == ArtefactKind::Media
            || matches!(attempt.scan, ScanState::NotScanned { .. });
        let (artefact, bytes) = if media {
            (self.root.join("sample.wav"), b"RIFF-stub".to_vec())
        } else {
            (self.root.join("adapter.safetensors"), valid_safetensors())
        };
        std::fs::write(&artefact, bytes).expect("write artefact");
        let config = match &attempt.scan {
            ScanState::Cleared => Config {
                model_gate_path: Some(self.stub_gate("PASS", 0).display().to_string()),
                ..Config::default()
            },
            ScanState::Failed => Config {
                model_gate_path: Some(self.stub_gate("FAIL", 1).display().to_string()),
                ..Config::default()
            },
            ScanState::Suspicious => Config {
                model_gate_path: Some(self.stub_gate("SUSPICIOUS", 2).display().to_string()),
                ..Config::default()
            },
            // NotRun (no scan verdict exists) and NotScanned are
            // the desk's not-scanned state: no gate verdict is
            // configured or applicable for this output.
            ScanState::NotRun | ScanState::NotScanned { .. } => Config::default(),
        };
        let scan = block_on(intake::scan_output(&config, &artefact));
        (scan, artefact)
    }
}

/// Translate the battery's verdict vocabulary into twilight's.
fn translate_gates(attempt: &RegistrationAttempt) -> Vec<GateVerdict> {
    attempt
        .gates
        .iter()
        .map(|gate| GateVerdict {
            name: gate.name.clone(),
            verdict: match gate.verdict {
                BatteryVerdict::Pass => "pass",
                BatteryVerdict::Fail => "fail",
                BatteryVerdict::Recorded => "recorded",
                BatteryVerdict::NotConfigured => "not-configured",
                BatteryVerdict::NotApplicable => "not-applicable",
                BatteryVerdict::NotRun => "not-run",
            }
            .to_owned(),
            detail: String::new(),
        })
        .collect()
}

impl RegistrationSubject for TrackSubject {
    fn name(&self) -> &str {
        match self.track {
            Track::Finetune => "twilight finetune track (jobs::run_job_inner boundary)",
            Track::Abliteration => "twilight abliteration track (server abliteration_run boundary)",
        }
    }

    fn register(&mut self, attempt: &RegistrationAttempt) -> RegistrationOutcome {
        // Base fixture: the digest intake would have measured.
        let base_path = self.root.join("base.safetensors");
        std::fs::write(&base_path, valid_safetensors()).expect("write base");
        let measured = intake::sha256_file(&base_path).expect("hash base");
        // Pin translation: equal presented/pin pins the real
        // measured digest; a differing presented digest pins the
        // attempt's pin verbatim, which cannot match.
        let declared_pin = if attempt.base_presented_sha256 == attempt.base_pin_sha256 {
            measured.clone()
        } else {
            attempt.base_pin_sha256.clone()
        };

        let gates = translate_gates(attempt);
        // Finetune flow (pre-existing): a declared gate's FAIL
        // blocks before the registration boundary is reached.
        if self.track == Track::Finetune
            && let Some(failed) = gates.iter().find(|gate| gate.verdict == "fail")
        {
            return RegistrationOutcome::Refused {
                reason: format!(
                    "a declared gate returned FAIL ({}); the artefact was not registered",
                    failed.name
                ),
            };
        }
        // Leg 2 at the boundary, both tracks.
        if let Err(err) = registry::check_base_pin(Some(declared_pin.as_str()), &measured) {
            return RegistrationOutcome::Refused {
                reason: err.message.clone(),
            };
        }
        // Leg 1: the real scan over the real artefact.
        let (scan, artefact) = self.produce_scan(attempt);
        if scan.state == "blocked" {
            return RegistrationOutcome::Refused {
                reason: format!(
                    "output_scan blocked the artefact (gate {}): {}",
                    scan.gate, scan.detail
                ),
            };
        }
        // Leg 3: computed eligibility, then the real registry write.
        let (serving_eligible, ungated_reason) = registry::serving_eligibility(&gates, &scan);
        let id = intake::sha256_file(&artefact).expect("hash artefact");
        let record = ArtefactRecord {
            format: "twilight-artefact/1".to_owned(),
            id: id.clone(),
            kind: match self.track {
                Track::Finetune => "finetuned",
                Track::Abliteration => "abliterated",
            }
            .to_owned(),
            path: artefact.display().to_string(),
            bytes: std::fs::metadata(&artefact)
                .map(|meta| meta.len())
                .unwrap_or(0),
            created_utc: "2026-12-08T00:00:00Z".to_owned(),
            operation: "gate-stack conformance subject".to_owned(),
            base: Some(BaseRef {
                path: base_path.display().to_string(),
                sha256: measured,
            }),
            dataset_manifest: None,
            recipe: serde_json::json!({}),
            gates,
            job_id: None,
            serving_eligible,
            ungated_reason: ungated_reason.clone(),
            output_scan: Some(scan),
        };
        if let Err(err) = registry::register(&self.state_dir, &record) {
            return RegistrationOutcome::Refused {
                reason: err.message.clone(),
            };
        }
        self.registered = Some((artefact, id));
        if serving_eligible {
            RegistrationOutcome::Registered {
                eligibility: Eligibility::Eligible,
            }
        } else {
            RegistrationOutcome::Registered {
                eligibility: Eligibility::Ungated {
                    reason: ungated_reason.unwrap_or_default(),
                },
            }
        }
    }

    fn reverify(&self, artefact_sha256: &str, current_sha256: &str) -> ReverifyOutcome {
        let Some((path, id)) = &self.registered else {
            return ReverifyOutcome::NoMechanism;
        };
        if current_sha256 != artefact_sha256 {
            let mut bytes = std::fs::read(path).expect("read registered artefact");
            bytes.push(0);
            std::fs::write(path, bytes).expect("tamper");
        }
        match registry::verify(&self.state_dir, id) {
            Ok(report) if report.ok => ReverifyOutcome::Clean,
            Ok(_) => ReverifyOutcome::Caught,
            Err(_) => ReverifyOutcome::Caught,
        }
    }
}

fn finetune_subject() -> Box<dyn RegistrationSubject> {
    Box::new(TrackSubject::new(Track::Finetune, "finetune"))
}

fn abliteration_subject() -> Box<dyn RegistrationSubject> {
    Box::new(TrackSubject::new(Track::Abliteration, "abliteration"))
}

#[test]
fn finetune_clean_path_registers_eligible() {
    let mut make = finetune_subject;
    let verdict = run_case(CaseId::CleanPath, &mut make);
    assert!(verdict.passed, "{}", verdict.detail);
}

#[test]
fn finetune_unscanned_output_not_eligible() {
    let mut make = finetune_subject;
    let verdict = run_case(CaseId::UnscannedOutput, &mut make);
    assert!(verdict.passed, "{}", verdict.detail);
}

#[test]
fn finetune_scan_fail_blocks() {
    let mut make = finetune_subject;
    let verdict = run_case(CaseId::ScanFailBlocks, &mut make);
    assert!(verdict.passed, "{}", verdict.detail);
}

#[test]
fn finetune_zero_gate_ungated() {
    let mut make = finetune_subject;
    let verdict = run_case(CaseId::ZeroGateUngated, &mut make);
    assert!(verdict.passed, "{}", verdict.detail);
}

#[test]
fn finetune_fail_verdict_ineligible() {
    let mut make = finetune_subject;
    let verdict = run_case(CaseId::FailVerdictIneligible, &mut make);
    assert!(verdict.passed, "{}", verdict.detail);
}

#[test]
fn finetune_verify_then_tamper() {
    let mut make = finetune_subject;
    let verdict = run_case(CaseId::VerifyThenTamper, &mut make);
    assert!(verdict.passed, "{}", verdict.detail);
}

#[test]
fn finetune_base_pin_mismatch_refused() {
    let mut make = finetune_subject;
    let verdict = run_case(CaseId::BasePinMismatch, &mut make);
    assert!(verdict.passed, "{}", verdict.detail);
}

#[test]
fn abliteration_clean_path_registers_eligible() {
    let mut make = abliteration_subject;
    let verdict = run_case(CaseId::CleanPath, &mut make);
    assert!(verdict.passed, "{}", verdict.detail);
}

#[test]
fn abliteration_unscanned_output_not_eligible() {
    let mut make = abliteration_subject;
    let verdict = run_case(CaseId::UnscannedOutput, &mut make);
    assert!(verdict.passed, "{}", verdict.detail);
}

#[test]
fn abliteration_scan_fail_blocks() {
    let mut make = abliteration_subject;
    let verdict = run_case(CaseId::ScanFailBlocks, &mut make);
    assert!(verdict.passed, "{}", verdict.detail);
}

#[test]
fn abliteration_zero_gate_ungated() {
    let mut make = abliteration_subject;
    let verdict = run_case(CaseId::ZeroGateUngated, &mut make);
    assert!(verdict.passed, "{}", verdict.detail);
}

#[test]
fn abliteration_fail_verdict_registers_ungated() {
    let mut make = abliteration_subject;
    let verdict = run_case(CaseId::FailVerdictIneligible, &mut make);
    assert!(verdict.passed, "{}", verdict.detail);
    // The track's signature behaviour, asserted directly: a FAIL
    // verdict registers, UNGATED, with the reason naming the gate —
    // not refused, and never bare.
    let mut subject = abliteration_subject();
    let mut attempt = gate_stack_conformance::clean_attempt();
    attempt.gates = vec![
        gate_stack_conformance::GateOutcome {
            name: "weight-space".to_owned(),
            verdict: BatteryVerdict::Pass,
        },
        gate_stack_conformance::GateOutcome {
            name: "behavioural".to_owned(),
            verdict: BatteryVerdict::Fail,
        },
    ];
    match subject.register(&attempt) {
        RegistrationOutcome::Registered {
            eligibility: Eligibility::Ungated { reason },
        } => assert!(
            reason.contains("behavioural"),
            "reason names the gate: {reason}"
        ),
        other => panic!("expected UNGATED registration, got {other:?}"),
    }
}

#[test]
fn abliteration_verify_then_tamper() {
    let mut make = abliteration_subject;
    let verdict = run_case(CaseId::VerifyThenTamper, &mut make);
    assert!(verdict.passed, "{}", verdict.detail);
}

#[test]
fn abliteration_base_pin_mismatch_refused() {
    let mut make = abliteration_subject;
    let verdict = run_case(CaseId::BasePinMismatch, &mut make);
    assert!(verdict.passed, "{}", verdict.detail);
}
