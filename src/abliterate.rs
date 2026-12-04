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
/// direction's dimension are skipped and counted.
pub fn apply_surgery(
    file: &mut SafeTensorsFile,
    direction: &[f32],
    alpha: f32,
) -> TwResult<SurgeryReport> {
    if !(alpha > 0.0 && alpha <= 1.0) {
        return Err(TwError::param("alpha must be in (0, 1]"));
    }
    let dim = direction.len();
    let mut changes = Vec::new();
    let mut modified = 0usize;
    let mut skipped = 0usize;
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
        let report = apply_surgery(&mut file, &[0.0, 1.0], 1.0).expect("surgery");
        assert_eq!(report.tensors_modified, 1);
        assert_eq!(report.tensors_skipped, 1);
        assert!(report.max_alignment_after < 1e-6);
        let tensor = &file.tensors[0];
        let values = file.tensor_f32(tensor).expect("decode");
        assert_eq!(values, vec![1.0, 0.0, 0.0, 0.0]);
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
