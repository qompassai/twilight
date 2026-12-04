//! The artefact registry: every artefact a track produces is recorded
//! with its full provenance chain — base artefact hash, dataset manifest
//! hash, recipe, and gate verdicts — before anything downstream may
//! consume it. Verification recomputes the chain link by link.

use std::path::Path;

use serde::{Deserialize, Serialize};

use crate::errors::{TwError, TwResult};
use crate::intake::sha256_file;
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
