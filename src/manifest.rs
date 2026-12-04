//! Dataset manifests: the frozen, hashed description of a training
//! dataset.
//!
//! A fine-tune job never trains on "a directory" — it trains on a
//! manifest. Creation walks the dataset root, hashes every file, and
//! stores the record; verification re-walks and demands the exact same
//! set with the exact same hashes, so what was reviewed is what trains.
//! Dataset law: estate-owned data only. The manifest records the
//! caller's source attestation verbatim; twilight enforces the freeze,
//! not the provenance claim.

use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

use crate::errors::{TwError, TwResult};
use crate::intake::sha256_file;
use crate::store;
use crate::time::now_utc_string;

/// Files in one dataset, bound.
pub const MANIFEST_FILES_MAX: usize = 4_096;

/// One file in a dataset.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ManifestFile {
    /// Path relative to the dataset root, `/`-separated.
    pub path: String,
    /// Size in bytes.
    pub bytes: u64,
    /// sha256 of the file's contents, hex.
    pub sha256: String,
}

/// A frozen dataset manifest (`twilight-dataset-manifest/1`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DatasetManifest {
    /// Format tag.
    pub format: String,
    /// Creation stamp, UTC.
    pub created_utc: String,
    /// Absolute dataset root as frozen.
    pub root: String,
    /// The caller's estate-owned-data attestation, verbatim.
    pub source_attestation: String,
    /// Files, sorted by relative path.
    pub files: Vec<ManifestFile>,
    /// File count, computed by code.
    pub file_count: usize,
    /// Total bytes, computed by code.
    pub total_bytes: u64,
    /// sha256 over the canonical file list — the manifest's identity.
    pub manifest_hash: String,
}

fn canonical_list(files: &[ManifestFile]) -> String {
    let mut text = String::new();
    for file in files {
        text.push_str(&format!("{}\0{}\0{}\n", file.path, file.bytes, file.sha256));
    }
    text
}

fn collect_files(root: &Path, dir: &Path, out: &mut Vec<PathBuf>) -> TwResult<()> {
    let mut entries: Vec<PathBuf> = std::fs::read_dir(dir)?
        .map(|entry| entry.map(|entry| entry.path()))
        .collect::<Result<_, _>>()?;
    entries.sort();
    for entry in entries {
        let metadata = std::fs::metadata(&entry)?;
        if metadata.is_dir() {
            collect_files(root, &entry, out)?;
        } else if metadata.is_file() {
            out.push(entry);
            if out.len() > MANIFEST_FILES_MAX {
                return Err(TwError::param(format!(
                    "dataset under {} exceeds {MANIFEST_FILES_MAX} files",
                    root.display()
                )));
            }
        }
    }
    Ok(())
}

/// Create and store a manifest over `root`.
///
/// `root` must sit inside one of the configured dataset roots (checked by
/// canonical path containment, never string prefix).
///
/// # Errors
/// Refuses when the root is outside every dataset root, is empty, or
/// exceeds the file bound.
pub fn create_manifest(
    state_dir: &Path,
    dataset_roots: &[PathBuf],
    root: &Path,
    source_attestation: &str,
) -> TwResult<DatasetManifest> {
    let canonical_root = root
        .canonicalize()
        .map_err(|err| TwError::param(format!("dataset root {}: {err}", root.display())))?;
    let contained = dataset_roots.iter().any(|base| {
        base.canonicalize()
            .map(|base| canonical_root.starts_with(base))
            .unwrap_or(false)
    });
    if !contained {
        return Err(TwError::gated(
            "dataset root is outside every configured dataset root",
        ));
    }
    if source_attestation.trim().is_empty() {
        return Err(TwError::param(
            "source_attestation is required (estate-owned data only)",
        ));
    }
    let mut paths = Vec::new();
    collect_files(&canonical_root, &canonical_root, &mut paths)?;
    if paths.is_empty() {
        return Err(TwError::param("dataset root holds no files"));
    }
    let mut files = Vec::new();
    let mut total_bytes = 0u64;
    for path in paths {
        let relative = path
            .strip_prefix(&canonical_root)
            .expect("collected under root")
            .to_string_lossy()
            .replace('\\', "/");
        let bytes = std::fs::metadata(&path)?.len();
        total_bytes += bytes;
        files.push(ManifestFile {
            path: relative,
            bytes,
            sha256: sha256_file(&path)?,
        });
    }
    files.sort_by(|a, b| a.path.cmp(&b.path));
    let manifest_hash = crate::intake::sha256_bytes(canonical_list(&files).as_bytes());
    let manifest = DatasetManifest {
        format: "twilight-dataset-manifest/1".to_owned(),
        created_utc: now_utc_string(),
        root: canonical_root.display().to_string(),
        source_attestation: source_attestation.to_owned(),
        file_count: files.len(),
        total_bytes,
        files,
        manifest_hash: manifest_hash.clone(),
    };
    store::ensure_layout(state_dir)?;
    store::write_json_atomic(
        &store::record_path(state_dir, "manifests", &manifest_hash),
        &manifest,
    )?;
    Ok(manifest)
}

/// Load a stored manifest by hash.
pub fn load_manifest(state_dir: &Path, manifest_hash: &str) -> TwResult<DatasetManifest> {
    store::validate_id(manifest_hash)?;
    store::read_json(&store::record_path(state_dir, "manifests", manifest_hash))
}

/// Verify a manifest against the live tree: the stored hash must match
/// the record's own file list, and the dataset root must still hold
/// exactly those files with exactly those hashes.
///
/// # Errors
/// Any drift — changed, missing, or extra file — refuses.
pub fn verify_manifest(manifest: &DatasetManifest) -> TwResult<()> {
    let recomputed = crate::intake::sha256_bytes(canonical_list(&manifest.files).as_bytes());
    if recomputed != manifest.manifest_hash {
        return Err(TwError::gated(
            "manifest record is internally inconsistent (hash mismatch)",
        ));
    }
    let root = Path::new(&manifest.root);
    if !root.is_dir() {
        return Err(TwError::gated(format!(
            "dataset root {} no longer exists",
            manifest.root
        )));
    }
    let mut paths = Vec::new();
    collect_files(root, root, &mut paths)?;
    if paths.len() != manifest.files.len() {
        return Err(TwError::gated(
            "dataset drift: file count differs from the frozen manifest",
        ));
    }
    for file in &manifest.files {
        let path = root.join(&file.path);
        if !path.is_file() {
            return Err(TwError::gated(format!(
                "dataset drift: {} is missing",
                file.path
            )));
        }
        if std::fs::metadata(&path)?.len() != file.bytes || sha256_file(&path)? != file.sha256 {
            return Err(TwError::gated(format!(
                "dataset drift: {} changed since the freeze",
                file.path
            )));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn freeze_then_verify_then_drift_is_caught() {
        let base = std::env::temp_dir().join(format!("tw-manifest-{}", std::process::id()));
        let root = base.join("data");
        let state = base.join("state");
        std::fs::create_dir_all(&root).expect("mkdir");
        std::fs::write(root.join("a.txt"), b"alpha").expect("write");
        let manifest = create_manifest(
            &state,
            std::slice::from_ref(&base),
            &root,
            "estate-owned fixture",
        )
        .expect("create");
        assert_eq!(manifest.file_count, 1);
        verify_manifest(&manifest).expect("verify");
        std::fs::write(root.join("a.txt"), b"changed").expect("rewrite");
        assert!(verify_manifest(&manifest).is_err());
        let _ = std::fs::remove_dir_all(&base);
    }

    #[test]
    fn root_outside_dataset_roots_is_refused() {
        let base = std::env::temp_dir().join(format!("tw-manifest-out-{}", std::process::id()));
        std::fs::create_dir_all(&base).expect("mkdir");
        std::fs::write(base.join("a.txt"), b"x").expect("write");
        let other = base.join("elsewhere");
        let result = create_manifest(&base.join("state"), &[other], &base, "fixture");
        assert!(result.is_err());
        let _ = std::fs::remove_dir_all(&base);
    }
}
