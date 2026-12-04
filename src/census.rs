//! The front desk's census work: engine detection and the model
//! artefact census.
//!
//! Engine detection follows twilight's A1 law: an engine is what its
//! responses say it is, never merely an open port. Each dialect has a
//! probe path and a response-shape check; a port that answers with the
//! wrong shape is reported as answering-but-unrecognised, not as the
//! engine it is not.

use std::path::{Path, PathBuf};

use serde::Serialize;

use crate::config::{Config, EngineConfig};
use crate::errors::TwResult;
use crate::http;
use crate::intake::{self, IntakeReport};

/// Engines probed in one detect call, bound.
pub const ENGINES_MAX: usize = 32;

/// One engine's detection outcome.
#[derive(Debug, Clone, Serialize)]
pub struct EngineReport {
    /// Configured name.
    pub name: String,
    /// Configured dialect.
    pub kind: String,
    /// Base URL as configured.
    pub base_url: String,
    /// `detected`, `answering-unrecognised`, or `unreachable`.
    pub state: String,
    /// Response-shape evidence (model count, version string, …).
    pub detail: String,
    /// Model names the engine reports, bounded.
    pub models: Vec<String>,
}

/// Model names kept per engine in a report.
pub const MODELS_PER_ENGINE_MAX: usize = 64;

fn probe_path(kind: &str) -> &'static str {
    match kind {
        "ollama" => "/api/tags",
        "openai" | "vllm" => "/v1/models",
        "llamacpp" => "/props",
        _ => "/",
    }
}

fn shape_models(kind: &str, value: &serde_json::Value) -> Option<Vec<String>> {
    let items = match kind {
        "ollama" => value.get("models")?.as_array()?,
        "openai" | "vllm" => value.get("data")?.as_array()?,
        "llamacpp" => {
            // /props carries default_generation_settings.model — a single
            // loaded model, reported as a one-element list when present.
            let model = value
                .get("default_generation_settings")?
                .get("model")?
                .as_str()?;
            return Some(vec![model.to_owned()]);
        }
        _ => return None,
    };
    let mut names = Vec::new();
    for item in items.iter().take(MODELS_PER_ENGINE_MAX) {
        if let Some(name) = item
            .get("name")
            .or_else(|| item.get("id"))
            .and_then(|name| name.as_str())
        {
            names.push(name.to_owned());
        }
    }
    Some(names)
}

/// Probe one configured engine.
pub async fn probe_engine(engine: &EngineConfig) -> EngineReport {
    let path = probe_path(&engine.kind);
    let base = EngineReport {
        name: engine.name.clone(),
        kind: engine.kind.clone(),
        base_url: engine.base_url.clone(),
        state: "unreachable".to_owned(),
        detail: String::new(),
        models: Vec::new(),
    };
    match http::get_json(&engine.base_url, path).await {
        Ok((status, value)) => match shape_models(&engine.kind, &value) {
            Some(models) => EngineReport {
                state: "detected".to_owned(),
                detail: format!(
                    "HTTP {status}; {} model(s) in the expected response shape",
                    models.len()
                ),
                models,
                ..base
            },
            None => EngineReport {
                state: "answering-unrecognised".to_owned(),
                detail: format!(
                    "HTTP {status} but the response does not match the {} shape",
                    engine.kind
                ),
                ..base
            },
        },
        Err(err) => EngineReport {
            detail: err.message.clone(),
            ..base
        },
    }
}

/// Probe every configured engine, in config order.
pub async fn detect_engines(config: &Config) -> Vec<EngineReport> {
    let mut reports = Vec::new();
    for engine in config.engines.iter().take(ENGINES_MAX) {
        reports.push(probe_engine(engine).await);
    }
    reports
}

/// Census one directory of model artefacts (non-recursive), bounded.
/// Each entry is classified by the intake gate's census mode: kind and
/// name-pattern state only — nothing is hashed or loaded here.
pub fn census_dir(dir: &Path) -> TwResult<(Vec<IntakeReport>, bool)> {
    let mut reports = Vec::new();
    let mut entries: Vec<PathBuf> = std::fs::read_dir(dir)?
        .map(|entry| entry.map(|entry| entry.path()))
        .collect::<Result<_, _>>()?;
    entries.sort();
    let truncated = entries.len() > intake::CENSUS_ENTRIES_MAX;
    entries.truncate(intake::CENSUS_ENTRIES_MAX);
    for entry in entries {
        reports.push(intake::census_report(&entry));
    }
    Ok((reports, truncated))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ollama_shape_is_recognised() {
        let value = serde_json::json!({"models": [{"name": "rose-default"}, {"name": "qwen"}]});
        assert_eq!(
            shape_models("ollama", &value).expect("shape"),
            vec!["rose-default".to_owned(), "qwen".to_owned()]
        );
        assert!(shape_models("ollama", &serde_json::json!({"data": []})).is_none());
    }
}
