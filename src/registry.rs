//! The artefact registry: every artefact a track produces is recorded
//! with its full provenance chain — base artefact hash, dataset manifest
//! hash, recipe, and gate verdicts — before anything downstream may
//! consume it. Verification recomputes the chain link by link.

use std::path::Path;

use serde::{Deserialize, Serialize};

use crate::errors::{TwError, TwResult};
use crate::intake::{OutputScan, sha256_file};
use crate::manifest;
use crate::store;

/// List page bound for registry and job listings.
pub const LIST_PAGE_MAX: usize = 100;

/// One gate's verdict in a run record.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GateVerdict {
    /// Gate name (`g-ident`, `media-qa`, `weight-space`, `intake`, …).
    pub name: String,
    /// `pass`, `fail`, `recorded`, `not-applicable`, `not-configured`,
    /// or `not-run`.
    pub verdict: String,
    /// The measured detail behind the verdict.
    pub detail: String,
}

/// A reference to a base artefact.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BaseRef {
    /// Path as recorded at run time.
    pub path: String,
    /// sha256 of the base artefact at run time.
    pub sha256: String,
}

/// A registered artefact (`twilight-artefact/1`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ArtefactRecord {
    /// Format tag.
    pub format: String,
    /// The artefact's own sha256 — also its registry id.
    pub id: String,
    /// `finetuned` or `abliterated`.
    pub kind: String,
    /// Where the artefact lives.
    pub path: String,
    /// Size in bytes.
    pub bytes: u64,
    /// Creation stamp, UTC.
    pub created_utc: String,
    /// The operation that produced it, in words.
    pub operation: String,
    /// The base artefact it derives from, when any.
    pub base: Option<BaseRef>,
    /// The dataset manifest hash it trained on, when any.
    pub dataset_manifest: Option<String>,
    /// The recipe as a JSON object (adapter, hyper-parameters, strength).
    pub recipe: serde_json::Value,
    /// Gate verdicts recorded by the run.
    pub gates: Vec<GateVerdict>,
    /// The job that produced it, when it came from the job runner.
    pub job_id: Option<String>,
    /// Whether the artefact may be served: computed at registration
    /// by the adapter gate stack ([`serving_eligibility`]), never
    /// asserted. Records written before the gate stack default to
    /// `false` — absence never reads as eligibility.
    #[serde(default)]
    pub serving_eligible: bool,
    /// Why the artefact is not serving-eligible, when it is not: the
    /// unmet gate-stack leg, in words.
    #[serde(default)]
    pub ungated_reason: Option<String>,
    /// The leg-1 output scan over the artefact, when its track ran
    /// one.
    #[serde(default)]
    pub output_scan: Option<OutputScan>,
}

impl ArtefactRecord {
    /// The ungated reason a consumer should see: the recorded one,
    /// or — for a record written before the adapter gate stack (no
    /// scan on record, no reason recorded) — the derived legacy
    /// reason. An eligible record has no reason.
    pub fn ungated_reason_display(&self) -> Option<String> {
        if self.serving_eligible {
            return None;
        }
        if let Some(reason) = &self.ungated_reason {
            return Some(reason.clone());
        }
        if self.output_scan.is_none() {
            return Some(
                "registered before the adapter gate stack; eligibility not computed".to_owned(),
            );
        }
        None
    }
}

/// The adapter gate stack's eligibility computation (legs 1 + 3),
/// pure over the run's verdicts and its output scan.
///
/// Eligible iff the scan cleared AND at least one gate verdict is
/// qualifying (`pass`, or `recorded` — a declared, run battery;
/// g-ident's recorded distance counts) AND no verdict is `fail`.
/// Otherwise ineligible, with the reason naming the unmet leg: a
/// blocked or absent scan is leg 1; a failed verdict names the gate;
/// no qualifying battery is leg 3. A `blocked` scan never reaches
/// this helper from either track's flow (registration is refused
/// earlier); it still answers ineligible here, sanely.
pub fn serving_eligibility(gates: &[GateVerdict], scan: &OutputScan) -> (bool, Option<String>) {
    if scan.state == "blocked" {
        return (
            false,
            Some(format!(
                "output scan blocked the artefact (leg 1): {}",
                scan.detail
            )),
        );
    }
    if scan.state != "cleared" {
        return (
            false,
            Some(format!(
                "output not scanned ({}): leg 1 cannot be met",
                scan.detail
            )),
        );
    }
    if let Some(failed) = gates.iter().find(|gate| gate.verdict == "fail") {
        return (
            false,
            Some(format!(
                "gate {} returned fail; not serving-eligible",
                failed.name
            )),
        );
    }
    if gates.is_empty() {
        return (
            false,
            Some("no gates declared; leg 3 requires a pre-registered battery".to_owned()),
        );
    }
    if !gates
        .iter()
        .any(|gate| gate.verdict == "pass" || gate.verdict == "recorded")
    {
        let verdicts = gates
            .iter()
            .map(|gate| format!("{}={}", gate.name, gate.verdict))
            .collect::<Vec<_>>()
            .join(", ");
        return (
            false,
            Some(format!(
                "no qualifying gate verdict ({verdicts}); leg 3 requires a \
                 declared, run battery"
            )),
        );
    }
    (true, None)
}

/// The leg-2 registration boundary: a spec-declared base pin must
/// equal the base digest measured at ingest, or registration is
/// refused, naming both digests. An undeclared pin is not checked —
/// the pin is the submitter's freeze, declared per run.
///
/// # Errors
/// The declared pin differs from the measured digest.
pub fn check_base_pin(declared_pin: Option<&str>, measured_sha256: &str) -> TwResult<()> {
    match declared_pin {
        Some(pin) if pin != measured_sha256 => Err(TwError::exec(format!(
            "base pin mismatch at registration: the spec pins {pin} but the base \
             measured at ingest is {measured_sha256}; refusing to register"
        ))),
        _ => Ok(()),
    }
}

/// Store an artefact record. The record's id must be the artefact's
/// sha256; the file on disk is hashed to confirm before anything is
/// written.
pub fn register(state_dir: &Path, record: &ArtefactRecord) -> TwResult<()> {
    store::ensure_layout(state_dir)?;
    let actual = sha256_file(Path::new(&record.path))?;
    if actual != record.id {
        return Err(TwError::exec(
            "artefact hash does not match its record id; refusing to register",
        ));
    }
    store::write_json_atomic(
        &store::record_path(state_dir, "artefacts", &record.id),
        record,
    )
}

/// Load one artefact record by id.
pub fn load(state_dir: &Path, id: &str) -> TwResult<ArtefactRecord> {
    store::validate_id(id)?;
    store::read_json(&store::record_path(state_dir, "artefacts", id))
}

/// List artefact ids, sorted, bounded page with the total count.
pub fn list_ids(state_dir: &Path, offset: usize, limit: usize) -> (Vec<String>, usize) {
    let all = store::list_record_ids(&state_dir.join("artefacts"), LIST_PAGE_MAX * 64);
    let total = all.len();
    let page = all
        .into_iter()
        .skip(offset)
        .take(limit.min(LIST_PAGE_MAX))
        .collect();
    (page, total)
}

/// One link of a provenance chain, as verified.
#[derive(Debug, Clone, Serialize)]
pub struct ChainLink {
    /// Link name (`output`, `base`, `dataset`).
    pub name: String,
    /// Whether the link verified.
    pub ok: bool,
    /// What was measured.
    pub detail: String,
}

/// The outcome of re-verifying one artefact's whole chain.
#[derive(Debug, Clone, Serialize)]
pub struct VerifyReport {
    /// Artefact id.
    pub id: String,
    /// True only when every link verified.
    pub ok: bool,
    /// Per-link results.
    pub links: Vec<ChainLink>,
}

/// Re-verify an artefact's provenance chain end to end: the output file
/// still hashes to its id, the base artefact still hashes to the
/// recorded value, and the dataset manifest is intact and its live tree
/// still matches the freeze.
pub fn verify(state_dir: &Path, id: &str) -> TwResult<VerifyReport> {
    let record = load(state_dir, id)?;
    let mut links = Vec::new();
    let output_ok = match sha256_file(Path::new(&record.path)) {
        Ok(hash) => hash == record.id,
        Err(_) => false,
    };
    links.push(ChainLink {
        name: "output".to_owned(),
        ok: output_ok,
        detail: if output_ok {
            "output file hashes to its registry id".to_owned()
        } else {
            "output file missing or hash mismatch".to_owned()
        },
    });
    if let Some(base) = &record.base {
        let base_ok = match sha256_file(Path::new(&base.path)) {
            Ok(hash) => hash == base.sha256,
            Err(_) => false,
        };
        links.push(ChainLink {
            name: "base".to_owned(),
            ok: base_ok,
            detail: if base_ok {
                "base artefact hashes to the recorded value".to_owned()
            } else {
                "base artefact missing or changed since the run".to_owned()
            },
        });
    }
    if let Some(manifest_hash) = &record.dataset_manifest {
        let dataset_link = match manifest::load_manifest(state_dir, manifest_hash) {
            Ok(loaded) => match manifest::verify_manifest(&loaded) {
                Ok(()) => ChainLink {
                    name: "dataset".to_owned(),
                    ok: true,
                    detail: "dataset manifest intact and live tree matches the freeze".to_owned(),
                },
                Err(err) => ChainLink {
                    name: "dataset".to_owned(),
                    ok: false,
                    detail: err.message.clone(),
                },
            },
            Err(err) => ChainLink {
                name: "dataset".to_owned(),
                ok: false,
                detail: err.message.clone(),
            },
        };
        links.push(dataset_link);
    }
    let ok = links.iter().all(|link| link.ok);
    Ok(VerifyReport {
        id: record.id.clone(),
        ok,
        links,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    fn verdict(name: &str, verdict: &str) -> GateVerdict {
        GateVerdict {
            name: name.to_owned(),
            verdict: verdict.to_owned(),
            detail: String::new(),
        }
    }

    fn scan(state: &str) -> OutputScan {
        OutputScan {
            format: "twilight-output-scan/1".to_owned(),
            state: state.to_owned(),
            gate: "model-gate".to_owned(),
            detail: format!("scan detail for {state}"),
            sha256: "0".repeat(64),
        }
    }

    #[test]
    fn eligibility_requires_a_qualifying_battery() {
        let cleared = scan("cleared");
        let (eligible, reason) = serving_eligibility(&[], &cleared);
        assert!(!eligible);
        assert!(reason.expect("reason").contains("leg 3"));

        let (eligible, reason) = serving_eligibility(&[verdict("media-qa", "pass")], &cleared);
        assert!(eligible);
        assert!(reason.is_none());

        let (eligible, _) = serving_eligibility(&[verdict("g-ident", "recorded")], &cleared);
        assert!(eligible, "a recorded distance is a declared, run battery");

        let (eligible, reason) = serving_eligibility(
            &[verdict("media-qa", "pass"), verdict("behavioural", "fail")],
            &cleared,
        );
        assert!(!eligible);
        assert!(reason.expect("reason").contains("behavioural"));

        let (eligible, reason) =
            serving_eligibility(&[verdict("media-qa", "not-configured")], &cleared);
        assert!(!eligible);
        assert!(reason.expect("reason").contains("not-configured"));
    }

    #[test]
    fn eligibility_requires_a_cleared_scan() {
        let gates = [verdict("media-qa", "pass")];
        let (eligible, reason) = serving_eligibility(&gates, &scan("not-scanned"));
        assert!(!eligible);
        assert!(reason.expect("reason").contains("leg 1"));
        let (eligible, reason) = serving_eligibility(&gates, &scan("blocked"));
        assert!(!eligible);
        assert!(reason.expect("reason").contains("leg 1"));
    }

    #[test]
    fn base_pin_compares_at_registration() {
        assert!(check_base_pin(None, "abc").is_ok());
        assert!(check_base_pin(Some("abc"), "abc").is_ok());
        let err = check_base_pin(Some("abc"), "def").expect_err("mismatch refuses");
        assert!(err.message.contains("abc") && err.message.contains("def"));
    }

    #[test]
    fn legacy_record_loads_ungated_with_a_derived_reason() {
        let legacy = r#"{
            "format": "twilight-artefact/1",
            "id": "0",
            "kind": "finetuned",
            "path": "/nonexistent/adapter.safetensors",
            "bytes": 1,
            "created_utc": "2026-12-03T00:00:00Z",
            "operation": "fine-tune via torch_script adapter",
            "base": null,
            "dataset_manifest": null,
            "recipe": {},
            "gates": [],
            "job_id": null
        }"#;
        let record: ArtefactRecord = serde_json::from_str(legacy).expect("legacy record loads");
        assert!(!record.serving_eligible);
        assert!(record.ungated_reason.is_none());
        assert!(record.output_scan.is_none());
        assert_eq!(
            record.ungated_reason_display().as_deref(),
            Some("registered before the adapter gate stack; eligibility not computed")
        );
    }

    #[test]
    fn register_and_verify_round_trip_catches_tamper() {
        let dir: PathBuf =
            std::env::temp_dir().join(format!("twilight-registry-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("create state dir");
        let artefact = dir.join("adapter.safetensors");
        std::fs::write(&artefact, b"weights").expect("write artefact");
        let id = sha256_file(&artefact).expect("hash artefact");
        let record = ArtefactRecord {
            format: "twilight-artefact/1".to_owned(),
            id: id.clone(),
            kind: "finetuned".to_owned(),
            path: artefact.display().to_string(),
            bytes: 7,
            created_utc: "2026-12-08T00:00:00Z".to_owned(),
            operation: "test".to_owned(),
            base: None,
            dataset_manifest: None,
            recipe: serde_json::json!({}),
            gates: vec![verdict("media-qa", "pass")],
            job_id: None,
            serving_eligible: true,
            ungated_reason: None,
            output_scan: Some(scan("cleared")),
        };
        register(&dir, &record).expect("register");
        let report = verify(&dir, &id).expect("verify");
        assert!(report.ok);
        std::fs::write(&artefact, b"weights-tampered").expect("tamper");
        let report = verify(&dir, &id).expect("verify after tamper");
        assert!(!report.ok);
    }
}
