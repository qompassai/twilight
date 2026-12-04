//! A minimal safetensors reader/writer.
//!
//! Safetensors is the estate's preferred weight format precisely because
//! it is data-only: a JSON header describing tensors, then raw bytes.
//! This module parses and validates that structure (the intake gate's
//! format check) and rewrites tensor data (the abliteration track's
//! surgery). It never executes anything from the file.

use std::collections::BTreeMap;
use std::path::Path;

use serde::Deserialize;

use crate::errors::{TwError, TwResult};

/// Header length bound in bytes (64 MiB is far beyond any real header).
pub const HEADER_BYTES_MAX: u64 = 64 * 1024 * 1024;

/// One tensor's header entry.
#[derive(Debug, Clone, PartialEq)]
pub struct TensorInfo {
    /// Tensor name.
    pub name: String,
    /// Dtype string as recorded (`F32`, `F16`, `BF16`, …).
    pub dtype: String,
    /// Dimension sizes.
    pub shape: Vec<usize>,
    /// Byte range within the data section.
    pub begin: usize,
    /// End byte (exclusive) within the data section.
    pub end: usize,
}

#[derive(Deserialize)]
struct RawTensor {
    dtype: String,
    shape: Vec<usize>,
    data_offsets: (usize, usize),
}

/// A parsed safetensors file held in memory.
#[derive(Debug)]
pub struct SafeTensorsFile {
    /// Header JSON, preserved verbatim for rewriting.
    pub header_json: String,
    /// Tensor table, sorted by name for deterministic output.
    pub tensors: Vec<TensorInfo>,
    /// The data section (everything after the header).
    pub data: Vec<u8>,
}

impl SafeTensorsFile {
    /// Parse and structurally validate a safetensors file.
    ///
    /// # Errors
    /// `TW-FORMAT` when the header is malformed, a tensor range escapes
    /// the data section, or ranges overlap.
    pub fn parse(bytes: &[u8]) -> TwResult<SafeTensorsFile> {
        if bytes.len() < 8 {
            return Err(TwError::new("TW-FORMAT", "file shorter than header length"));
        }
        let header_len = u64::from_le_bytes(bytes[..8].try_into().expect("8 bytes"));
        if header_len > HEADER_BYTES_MAX || header_len == 0 {
            return Err(TwError::new("TW-FORMAT", "header length out of bounds"));
        }
        let header_len = usize::try_from(header_len)
            .map_err(|_| TwError::new("TW-FORMAT", "header length overflows usize"))?;
        let header_end = 8usize
            .checked_add(header_len)
            .ok_or_else(|| TwError::new("TW-FORMAT", "header end overflow"))?;
        if header_end > bytes.len() {
            return Err(TwError::new("TW-FORMAT", "header escapes file"));
        }
        let header_json = std::str::from_utf8(&bytes[8..header_end])
            .map_err(|_| TwError::new("TW-FORMAT", "header is not UTF-8"))?
            .to_owned();
        let raw: BTreeMap<String, serde_json::Value> = serde_json::from_str(&header_json)
            .map_err(|err| TwError::new("TW-FORMAT", format!("header JSON: {err}")))?;
        let data_len = bytes.len() - header_end;
        let mut tensors = Vec::new();
        for (name, value) in &raw {
            if name == "__metadata__" {
                continue;
            }
            let tensor: RawTensor = serde_json::from_value(value.clone())
                .map_err(|err| TwError::new("TW-FORMAT", format!("tensor {name}: {err}")))?;
            let (begin, end) = tensor.data_offsets;
            if begin > end || end > data_len {
                return Err(TwError::new(
                    "TW-FORMAT",
                    format!("tensor {name} range escapes data section"),
                ));
            }
            tensors.push(TensorInfo {
                name: name.clone(),
                dtype: tensor.dtype,
                shape: tensor.shape,
                begin,
                end,
            });
        }
        tensors.sort_by_key(|tensor| tensor.begin);
        let mut covered_end = 0usize;
        for tensor in &tensors {
            if tensor.begin < covered_end {
                return Err(TwError::new("TW-FORMAT", "tensor ranges overlap"));
            }
            covered_end = covered_end.max(tensor.end);
        }
        Ok(SafeTensorsFile {
            header_json,
            tensors,
            data: bytes[header_end..].to_vec(),
        })
    }

    /// Load and parse from a path.
    pub fn load(path: &Path) -> TwResult<SafeTensorsFile> {
        let bytes = std::fs::read(path)?;
        Self::parse(&bytes)
    }

    /// Serialize back to the on-disk byte shape (header + data).
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(8 + self.header_json.len() + self.data.len());
        out.extend_from_slice(&(self.header_json.len() as u64).to_le_bytes());
        out.extend_from_slice(self.header_json.as_bytes());
        out.extend_from_slice(&self.data);
        out
    }

    /// The tensor's raw bytes.
    pub fn tensor_bytes(&self, tensor: &TensorInfo) -> &[u8] {
        &self.data[tensor.begin..tensor.end]
    }

    /// Decode a tensor to `f32` values. Supports F32, F16, BF16.
    ///
    /// # Errors
    /// `TW-FORMAT` on an unsupported dtype or a byte length that does not
    /// match the shape.
    pub fn tensor_f32(&self, tensor: &TensorInfo) -> TwResult<Vec<f32>> {
        let raw = self.tensor_bytes(tensor);
        let count: usize = tensor.shape.iter().product();
        let values = match tensor.dtype.as_str() {
            "F32" => {
                if raw.len() != count * 4 {
                    return Err(TwError::new("TW-FORMAT", "F32 byte count mismatch"));
                }
                raw.as_chunks::<4>()
                    .0
                    .iter()
                    .map(|chunk| f32::from_le_bytes(*chunk))
                    .collect()
            }
            "F16" => {
                if raw.len() != count * 2 {
                    return Err(TwError::new("TW-FORMAT", "F16 byte count mismatch"));
                }
                raw.as_chunks::<2>()
                    .0
                    .iter()
                    .map(|chunk| f16_to_f32(u16::from_le_bytes(*chunk)))
                    .collect()
            }
            "BF16" => {
                if raw.len() != count * 2 {
                    return Err(TwError::new("TW-FORMAT", "BF16 byte count mismatch"));
                }
                raw.as_chunks::<2>()
                    .0
                    .iter()
                    .map(|chunk| f32::from_bits((u16::from_le_bytes(*chunk) as u32) << 16))
                    .collect()
            }
            other => {
                return Err(TwError::new(
                    "TW-FORMAT",
                    format!("unsupported dtype {other}"),
                ));
            }
        };
        Ok(values)
    }

    /// Replace a tensor's data from `f32` values, converting to its dtype.
    ///
    /// # Errors
    /// `TW-FORMAT` when the value count differs from the tensor's shape.
    pub fn set_tensor_f32(&mut self, name: &str, values: &[f32]) -> TwResult<()> {
        let tensor = self
            .tensors
            .iter()
            .find(|tensor| tensor.name == name)
            .cloned()
            .ok_or_else(|| TwError::new("TW-FORMAT", format!("no tensor {name}")))?;
        let count: usize = tensor.shape.iter().product();
        if values.len() != count {
            return Err(TwError::new("TW-FORMAT", "value count mismatch"));
        }
        let encoded: Vec<u8> = match tensor.dtype.as_str() {
            "F32" => values
                .iter()
                .flat_map(|value| value.to_le_bytes())
                .collect(),
            "F16" => values
                .iter()
                .flat_map(|value| f32_to_f16(*value).to_le_bytes())
                .collect(),
            "BF16" => values
                .iter()
                .flat_map(|value| ((value.to_bits() >> 16) as u16).to_le_bytes())
                .collect(),
            other => {
                return Err(TwError::new(
                    "TW-FORMAT",
                    format!("unsupported dtype {other}"),
                ));
            }
        };
        assert_eq!(encoded.len(), tensor.end - tensor.begin);
        self.data[tensor.begin..tensor.end].copy_from_slice(&encoded);
        Ok(())
    }
}

/// Convert an IEEE 754 half-precision value to `f32`.
pub fn f16_to_f32(half: u16) -> f32 {
    let sign = ((half >> 15) & 1) as u32;
    let exponent = ((half >> 10) & 0x1f) as i32;
    let fraction = (half & 0x3ff) as u32;
    let bits = if exponent == 0 {
        if fraction == 0 {
            sign << 31
        } else {
            // Subnormal: normalize by shifting the fraction up.
            let mut exp = -14i32;
            let mut frac = fraction;
            while frac & 0x400 == 0 {
                frac <<= 1;
                exp -= 1;
            }
            frac &= 0x3ff;
            (sign << 31) | (((exp + 127) as u32) << 23) | (frac << 13)
        }
    } else if exponent == 0x1f {
        (sign << 31) | (0xff << 23) | (fraction << 13)
    } else {
        (sign << 31) | (((exponent - 15 + 127) as u32) << 23) | (fraction << 13)
    };
    f32::from_bits(bits)
}

/// Convert an `f32` to IEEE 754 half-precision (round-to-nearest-even).
pub fn f32_to_f16(value: f32) -> u16 {
    let bits = value.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exponent = ((bits >> 23) & 0xff) as i32;
    let fraction = bits & 0x7f_ffff;
    if exponent == 0xff {
        return sign | 0x7c00 | if fraction != 0 { 0x200 } else { 0 };
    }
    let exp16 = exponent - 112;
    if exp16 >= 0x1f {
        return sign | 0x7c00;
    }
    if exp16 <= 0 {
        if exp16 < -10 {
            return sign;
        }
        let frac = fraction | 0x80_0000;
        let shift = (14 - exp16) as u32;
        let mut half_frac = frac >> shift;
        let remainder = frac & ((1u32 << shift) - 1);
        let halfway = 1u32 << (shift - 1);
        if remainder > halfway || (remainder == halfway && half_frac & 1 == 1) {
            half_frac += 1;
        }
        return sign | (half_frac as u16);
    }
    let mut half = sign | ((exp16 as u16) << 10) | ((fraction >> 13) as u16);
    let remainder = fraction & 0x1fff;
    if remainder > 0x1000 || (remainder == 0x1000 && half & 1 == 1) {
        half += 1;
    }
    half
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fixture_bytes() -> Vec<u8> {
        let header = r#"{"w":{"dtype":"F32","shape":[2,2],"data_offsets":[0,16]}}"#;
        let mut bytes = Vec::new();
        bytes.extend_from_slice(&(header.len() as u64).to_le_bytes());
        bytes.extend_from_slice(header.as_bytes());
        for value in [1.0f32, 2.0, 3.0, 4.0] {
            bytes.extend_from_slice(&value.to_le_bytes());
        }
        bytes
    }

    #[test]
    fn parses_and_round_trips() {
        let parsed = SafeTensorsFile::parse(&fixture_bytes()).expect("parse");
        assert_eq!(parsed.tensors.len(), 1);
        assert_eq!(
            parsed.tensor_f32(&parsed.tensors[0]).expect("f32"),
            vec![1.0, 2.0, 3.0, 4.0]
        );
        assert_eq!(parsed.to_bytes(), fixture_bytes());
    }

    #[test]
    fn escaping_range_is_refused() {
        let header = r#"{"w":{"dtype":"F32","shape":[2,2],"data_offsets":[0,99]}}"#;
        let mut bytes = Vec::new();
        bytes.extend_from_slice(&(header.len() as u64).to_le_bytes());
        bytes.extend_from_slice(header.as_bytes());
        bytes.extend_from_slice(&[0u8; 16]);
        assert!(SafeTensorsFile::parse(&bytes).is_err());
    }

    #[test]
    fn f16_round_trip_is_close() {
        for value in [0.0f32, 1.5, -2.25, 100.0, 0.001] {
            let back = f16_to_f32(f32_to_f16(value));
            assert!((back - value).abs() < 0.01, "{value} -> {back}");
        }
    }
}
