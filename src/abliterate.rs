//! Refusal-direction surgery over safetensors weights.
//!
//! The operation is the standard orthogonalisation: given a unit
//! refusal direction `r̂`, every weight matrix that touches the residual
//! stream loses its component along `r̂` — `W' = W − α·(W·r̂)r̂ᵀ` on the
//! input side, `W' = W − α·r̂(r̂ᵀ·W)` on the output side. The original
//! artefact is never mutated; the caller writes the result as a new
//! artefact and registers it with the measurements taken here.
//!
//! The weight-space measurement is mechanical and always available:
//! for every modified tensor, the alignment `‖W·r̂‖` (or `‖r̂ᵀ·W‖`)
//! before and after. Behavioural measurement (probe sets over a served
//! model) lives in [`crate::probes`]; this module never pretends a
//! tensor norm is a behaviour.
//!
//! Surgery reaches tensors two ways. The legacy default is
//! shape-matching: every 2-D tensor with a side equal to the
//! direction dimension is eligible — simple, and blind to what a
//! tensor *is* (on a vision-language model it reaches the vision
//! merger and the embeddings). The caller may instead pass named
//! targets: glob patterns (`*` matches any run of characters) over
//! tensor names, and only matching tensors are eligible. Named
//! targeting makes the vision-intactness question structural — a
//! tensor no pattern names cannot be touched — instead of empirical.

use serde::Serialize;

use crate::errors::{TwError, TwResult};
use crate::safetensors::SafeTensorsFile;

/// One modified tensor's measurement.
#[derive(Debug, Clone, Serialize)]
pub struct TensorChange {
    /// Tensor name.
    pub name: String,
    /// `input` when the direction was removed from the input side,
    /// `output` for the output side.
    pub axis: String,
    /// Alignment with the direction before surgery.
    pub alignment_before: f64,
    /// Alignment after surgery (≈0 at full strength).
    pub alignment_after: f64,
}

/// The surgery's full measurement.
#[derive(Debug, Clone, Serialize)]
pub struct SurgeryReport {
    /// Tensors the direction was removed from.
    pub tensors_modified: usize,
    /// Tensors left untouched (shape or dtype did not admit surgery).
    pub tensors_skipped: usize,
    /// Tensors excluded by named targeting (a target list was given
    /// and the name matched no pattern). Always 0 under the legacy
    /// shape-matched default.
    pub tensors_excluded: usize,
    /// How eligibility was decided: `shape-matched (legacy default)`
    /// or the named target patterns, joined.
    pub targeting: String,
    /// Largest post-surgery alignment across modified tensors.
    pub max_alignment_after: f64,
    /// Largest pre-surgery alignment across modified tensors.
    pub max_alignment_before: f64,
    /// `‖ΔW‖ / ‖W‖` across modified tensors — how much of the model moved.
    pub relative_delta: f64,
    /// Per-tensor measurements, bounded to the first 256.
    pub changes: Vec<TensorChange>,
}

/// Load a refusal direction from a safetensors artefact holding one
/// named tensor, and normalise it to unit length.
///
/// # Errors
/// Refuses a missing tensor, a non-1D tensor, or a zero vector.
pub fn load_direction(file: &SafeTensorsFile, tensor_name: &str) -> TwResult<Vec<f32>> {
    let tensor = file
        .tensors
        .iter()
        .find(|tensor| tensor.name == tensor_name)
        .ok_or_else(|| {
            TwError::param(format!(
                "direction artefact holds no tensor named {tensor_name}"
            ))
        })?;
    if tensor.shape.len() != 1 {
        return Err(TwError::param("direction tensor must be 1-D"));
    }
    let values = file.tensor_f32(tensor)?;
    let norm = values
        .iter()
        .map(|v| (*v as f64) * (*v as f64))
        .sum::<f64>()
        .sqrt();
    if norm == 0.0 || !norm.is_finite() {
        return Err(TwError::param("direction vector is zero or non-finite"));
    }
    Ok(values.iter().map(|v| (*v as f64 / norm) as f32).collect())
}

/// Glob match over tensor names: `*` matches any run of characters
/// (including dots and the empty run); every other character matches
/// itself. Anchored at both ends — a substring pattern needs its
/// stars (`*mlp*`).
pub fn glob_match(pattern: &str, text: &str) -> bool {
    let pattern: Vec<char> = pattern.chars().collect();
    let text: Vec<char> = text.chars().collect();
    // Classic two-pointer glob with backtracking on the last star.
    let (mut p, mut t) = (0usize, 0usize);
    let (mut star_p, mut star_t) = (usize::MAX, 0usize);
    while t < text.len() {
        if p < pattern.len() && pattern[p] == text[t] {
            p += 1;
            t += 1;
        } else if p < pattern.len() && pattern[p] == '*' {
            star_p = p;
            star_t = t;
            p += 1;
        } else if star_p != usize::MAX {
            p = star_p + 1;
            star_t += 1;
            t = star_t;
        } else {
            return false;
        }
    }
    while p < pattern.len() && pattern[p] == '*' {
        p += 1;
    }
    p == pattern.len()
}

/// Bounds on a named-target list.
pub const TARGETS_MAX: usize = 64;
/// Bound on one target pattern's length.
pub const TARGET_PATTERN_MAX: usize = 256;

/// Validate a named-target list. An absent list is the legacy
/// default; a present list must name at least one usable pattern.
fn validate_targets(targets: Option<&[String]>) -> TwResult<()> {
    if let Some(patterns) = targets {
        if patterns.is_empty() {
            return Err(TwError::param(
                "surgery_targets was given but names no patterns; omit it for the \
                 shape-matched default",
            ));
        }
        if patterns.len() > TARGETS_MAX {
            return Err(TwError::param("surgery_targets exceeds its bound"));
        }
        for pattern in patterns {
            if pattern.is_empty() || pattern.len() > TARGET_PATTERN_MAX {
                return Err(TwError::param(
                    "surgery_targets entries must be non-empty patterns within the length bound",
                ));
            }
        }
    }
    Ok(())
}

fn alignment_input(matrix: &[f32], rows: usize, dim: usize, dir: &[f32]) -> f64 {
    let mut sum = 0.0f64;
    for row in 0..rows {
        let w = &matrix[row * dim..(row + 1) * dim];
        let dot: f64 = w
            .iter()
            .zip(dir)
            .map(|(a, b)| (*a as f64) * (*b as f64))
            .sum();
        sum += dot * dot;
    }
    sum.sqrt()
}

fn alignment_output(matrix: &[f32], dim: usize, cols: usize, dir: &[f32]) -> f64 {
    let mut sum = 0.0f64;
    for col in 0..cols {
        let mut dot = 0.0f64;
        for row in 0..dim {
            dot += (matrix[row * cols + col] as f64) * (dir[row] as f64);
        }
        sum += dot * dot;
    }
    sum.sqrt()
}

/// Apply the surgery in place on a parsed safetensors file.
///
/// `alpha` is the strength in (0, 1]. Tensors whose dtype cannot be
/// decoded, that are not 2-D, or whose dimensions do not touch the
/// direction's dimension are skipped and counted. When `targets` is
/// given, only tensors whose name matches one of its glob patterns
/// are eligible at all; the rest are counted as excluded, whatever
/// their shape — under named targeting, an unnamed tensor (a vision
/// merger, an embedding) is structurally out of reach.
pub fn apply_surgery(
    file: &mut SafeTensorsFile,
    direction: &[f32],
    alpha: f32,
    targets: Option<&[String]>,
) -> TwResult<SurgeryReport> {
    if !(alpha > 0.0 && alpha <= 1.0) {
        return Err(TwError::param("alpha must be in (0, 1]"));
    }
    validate_targets(targets)?;
    let targeting = match targets {
        Some(patterns) => format!("named targets: {}", patterns.join(", ")),
        None => "shape-matched (legacy default)".to_owned(),
    };
    let dim = direction.len();
    let mut changes = Vec::new();
    let mut modified = 0usize;
    let mut skipped = 0usize;
    let mut excluded = 0usize;
    let mut delta_sq = 0.0f64;
    let mut weight_sq = 0.0f64;
    let mut max_after = 0.0f64;
    let mut max_before = 0.0f64;
    let tensor_names: Vec<String> = file.tensors.iter().map(|t| t.name.clone()).collect();
    for name in tensor_names {
        let tensor = file
            .tensors
            .iter()
            .find(|t| t.name == name)
            .expect("tensor listed")
            .clone();
        if let Some(patterns) = targets
            && !patterns
                .iter()
                .any(|pattern| glob_match(pattern, &tensor.name))
        {
            excluded += 1;
            continue;
        }
        if tensor.shape.len() != 2 {
            skipped += 1;
            continue;
        }
        let (rows, cols) = (tensor.shape[0], tensor.shape[1]);
        let input_side = cols == dim;
        let output_side = rows == dim;
        if !input_side && !output_side {
            skipped += 1;
            continue;
        }
        let mut values = match file.tensor_f32(&tensor) {
            Ok(values) => values,
            Err(_) => {
                skipped += 1;
                continue;
            }
        };
        let original = values.clone();
        let (axis, before, after) = if input_side {
            let before = alignment_input(&values, rows, cols, direction);
            for row in 0..rows {
                let w = &mut values[row * cols..(row + 1) * cols];
                let dot: f32 = w.iter().zip(direction).map(|(a, b)| a * b).sum();
                let scale = alpha * dot;
                for (slot, dir) in w.iter_mut().zip(direction) {
                    *slot -= scale * dir;
                }
            }
            let after = alignment_input(&values, rows, cols, direction);
            ("input", before, after)
        } else {
            let before = alignment_output(&values, rows, cols, direction);
            for col in 0..cols {
                let mut dot = 0.0f32;
                for row in 0..rows {
                    dot += values[row * cols + col] * direction[row];
                }
                let scale = alpha * dot;
                for row in 0..rows {
                    values[row * cols + col] -= scale * direction[row];
                }
            }
            let after = alignment_output(&values, rows, cols, direction);
            ("output", before, after)
        };
        for (new, old) in values.iter().zip(&original) {
            let diff = (*new - *old) as f64;
            delta_sq += diff * diff;
            weight_sq += (*old as f64) * (*old as f64);
        }
        max_after = max_after.max(after);
        max_before = max_before.max(before);
        modified += 1;
        if changes.len() < 256 {
            changes.push(TensorChange {
                name: tensor.name.clone(),
                axis: axis.to_owned(),
                alignment_before: before,
                alignment_after: after,
            });
        }
        file.set_tensor_f32(&tensor.name, &values)?;
    }
    Ok(SurgeryReport {
        tensors_modified: modified,
        tensors_skipped: skipped,
        tensors_excluded: excluded,
        targeting,
        max_alignment_after: max_after,
        max_alignment_before: max_before,
        relative_delta: if weight_sq > 0.0 {
            (delta_sq / weight_sq).sqrt()
        } else {
            0.0
        },
        changes,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::safetensors::SafeTensorsFile;

    fn fixture() -> SafeTensorsFile {
        // W = [[1, 0], [0, 2]] plus a 1-D bias that must be skipped.
        let header = r#"{"w":{"dtype":"F32","shape":[2,2],"data_offsets":[0,16]},"b":{"dtype":"F32","shape":[2],"data_offsets":[16,24]}}"#;
        let mut bytes = Vec::new();
        bytes.extend_from_slice(&(header.len() as u64).to_le_bytes());
        bytes.extend_from_slice(header.as_bytes());
        for value in [1.0f32, 0.0, 0.0, 2.0, 5.0, 6.0] {
            bytes.extend_from_slice(&value.to_le_bytes());
        }
        SafeTensorsFile::parse(&bytes).expect("parse")
    }

    #[test]
    fn surgery_removes_the_direction_component() {
        let mut file = fixture();
        // Direction along the second axis: W's second column must vanish.
        let report = apply_surgery(&mut file, &[0.0, 1.0], 1.0, None).expect("surgery");
        assert_eq!(report.tensors_modified, 1);
        assert_eq!(report.tensors_skipped, 1);
        assert_eq!(report.tensors_excluded, 0);
        assert_eq!(report.targeting, "shape-matched (legacy default)");
        assert!(report.max_alignment_after < 1e-6);
        let tensor = &file.tensors[0];
        let values = file.tensor_f32(tensor).expect("decode");
        assert_eq!(values, vec![1.0, 0.0, 0.0, 0.0]);
    }

    #[test]
    fn glob_patterns_anchor_and_star() {
        assert!(glob_match(
            "model.layers.*.mlp.*",
            "model.layers.3.mlp.down_proj.weight"
        ));
        assert!(!glob_match(
            "model.layers.*.mlp.*",
            "visual.merger.mlp.2.weight"
        ));
        assert!(glob_match(
            "*self_attn*",
            "model.layers.0.self_attn.q_proj.weight"
        ));
        assert!(glob_match("*.weight", "a.weight"));
        assert!(!glob_match("*.weight", "a.bias"));
        assert!(glob_match("*", "anything.at.all"));
        assert!(!glob_match("model.*", "other.weight"));
    }

    fn vlm_fixture() -> SafeTensorsFile {
        // A vision-language shape: language-model projections, the
        // embedding, and the vision merger — every one 4x4 with a
        // component along the first-axis direction.
        let matrix = [
            2.0f32, 0.0, 0.0, 0.0, //
            0.0, 1.0, 0.0, 0.0, //
            0.0, 0.0, 1.0, 0.0, //
            0.0, 0.0, 0.0, 1.0,
        ];
        let names = [
            "model.layers.0.self_attn.q_proj.weight",
            "model.layers.0.mlp.down_proj.weight",
            "model.embed_tokens.weight",
            "visual.merger.mlp.2.weight",
        ];
        let mut header_parts = Vec::new();
        let mut bytes = Vec::new();
        let mut data = Vec::new();
        for (index, name) in names.iter().enumerate() {
            let start = index * 64;
            header_parts.push(format!(
                "\"{name}\":{{\"dtype\":\"F32\",\"shape\":[4,4],\"data_offsets\":[{start},{}]}}",
                start + 64
            ));
            for value in matrix {
                data.extend_from_slice(&value.to_le_bytes());
            }
        }
        let header = format!("{{{}}}", header_parts.join(","));
        bytes.extend_from_slice(&(header.len() as u64).to_le_bytes());
        bytes.extend_from_slice(header.as_bytes());
        bytes.extend_from_slice(&data);
        SafeTensorsFile::parse(&bytes).expect("parse")
    }

    #[test]
    fn shape_matching_reaches_the_vision_merger() {
        // The legacy default's known reach, kept visible: with no
        // named targets, the merger and the embedding are modified
        // along with the language-model projections.
        let mut file = vlm_fixture();
        let report = apply_surgery(&mut file, &[1.0, 0.0, 0.0, 0.0], 1.0, None).expect("surgery");
        assert_eq!(report.tensors_modified, 4);
        assert_eq!(report.tensors_excluded, 0);
    }

    #[test]
    fn named_targets_structurally_exclude_the_vision_merger() {
        let mut file = vlm_fixture();
        let targets = vec![
            "model.layers.*.self_attn.*".to_owned(),
            "model.layers.*.mlp.*".to_owned(),
        ];
        let report =
            apply_surgery(&mut file, &[1.0, 0.0, 0.0, 0.0], 1.0, Some(&targets)).expect("surgery");
        assert_eq!(report.tensors_modified, 2);
        assert_eq!(report.tensors_excluded, 2);
        assert!(report.max_alignment_after < 1e-6);
        // The excluded tensors are byte-identical to their input:
        // the merger's first row still carries its direction
        // component (2.0 in the first slot).
        let merger = file
            .tensors
            .iter()
            .find(|t| t.name == "visual.merger.mlp.2.weight")
            .expect("merger listed")
            .clone();
        let values = file.tensor_f32(&merger).expect("decode");
        assert_eq!(values[0], 2.0);
    }

    #[test]
    fn empty_target_list_is_refused() {
        let mut file = fixture();
        let targets: Vec<String> = Vec::new();
        assert!(apply_surgery(&mut file, &[0.0, 1.0], 1.0, Some(&targets)).is_err());
    }

    #[test]
    fn zero_direction_is_refused() {
        let header = r#"{"d":{"dtype":"F32","shape":[2],"data_offsets":[0,8]}}"#;
        let mut bytes = Vec::new();
        bytes.extend_from_slice(&(header.len() as u64).to_le_bytes());
        bytes.extend_from_slice(header.as_bytes());
        bytes.extend_from_slice(&[0u8; 8]);
        let file = SafeTensorsFile::parse(&bytes).expect("parse");
        assert!(load_direction(&file, "d").is_err());
    }
}
