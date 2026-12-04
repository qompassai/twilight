//! Fail-closed configuration.
//!
//! Twilight reads one optional TOML file. When a file is named explicitly
//! (via `--config` or `TWILIGHT_CONFIG`) it must exist and parse; when the
//! default path simply does not exist, built-in defaults apply. A file that
//! exists but is malformed, carries an unknown key, or names an out-of-range
//! value refuses startup — configuration is never guessed at.

use std::path::{Path, PathBuf};

use serde::Deserialize;

use crate::errors::{TwError, TwResult};

/// Maximum accepted config file size in bytes.
pub const CONFIG_BYTES_MAX: u64 = 64 * 1024;

/// One local engine the front desk can probe.
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct EngineConfig {
    /// Caller-facing engine name, unique within the file.
    pub name: String,
    /// Detection dialect: `ollama`, `openai`, `llamacpp`, or `vllm`.
    pub kind: String,
    /// Base URL, `http://` on a local interface; https is refused (the
    /// minimal client speaks plain HTTP to local engines only).
    pub base_url: String,
}

/// GPU idle-gate policy for training jobs.
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct GpuConfig {
    /// `nvidia-smi` index jobs may target. On primo this is the RTX 4070.
    pub device_index: u32,
    /// `nvidia-smi` index that must never be a job target (the A6000).
    pub protected_device_index: u32,
    /// Maximum GPU utilisation percent that still counts as idle.
    pub idle_util_max_pct: u32,
    /// Consecutive idle samples required before a job may start.
    pub idle_samples: u32,
    /// Seconds between idle samples.
    pub idle_interval_secs: u64,
    /// Overall deadline for a job, including its idle wait, in seconds.
    pub job_deadline_secs: u64,
}

impl Default for GpuConfig {
    fn default() -> Self {
        Self {
            device_index: 0,
            protected_device_index: 1,
            idle_util_max_pct: 10,
            idle_samples: 6,
            idle_interval_secs: 10,
            job_deadline_secs: 7_200,
        }
    }
}

/// External gate hooks. Each is an argv template; an unset hook is
/// *not configured*, which the run record states plainly.
#[derive(Debug, Clone, Default, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct GatesConfig {
    /// argv for the g-ident callable stage; the hook appends
    /// `<reference_image> <candidate_image>` and reads a JSON distance.
    /// The stage is an internal measurement instrument; twilight records
    /// its raw output and applies only a threshold the job itself declares
    /// (per-production enrolment calibration — no universal threshold).
    pub g_ident_command: Option<Vec<String>>,
    /// argv for the media-QA gate script; the hook appends
    /// `--preset <preset> <media_file>` and gates on its exit code.
    pub media_qa_command: Option<Vec<String>>,
}

/// Trainer adapter commands.
#[derive(Debug, Clone, Default, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AdaptersConfig {
    /// argv prefix for the torch-script adapter; the job spec path is
    /// appended. The script owns the training; twilight owns the gates.
    pub torch_script_command: Option<Vec<String>>,
    /// argv prefix for the ai-toolkit adapter; the generated job config
    /// path is appended.
    pub ai_toolkit_command: Option<Vec<String>>,
}

/// The whole configuration, as parsed.
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Config {
    /// Directory holding manifests, jobs, artefacts, and outputs.
    pub state_dir: Option<String>,
    /// Directories the model census reads by default.
    #[serde(default)]
    pub model_dirs: Vec<String>,
    /// Roots under which dataset directories may be frozen into manifests.
    /// Empty means dataset creation refuses (fail-closed).
    #[serde(default)]
    pub dataset_roots: Vec<String>,
    /// Path to the pinned gguf-radar binary; unset means GGUF intake
    /// refuses (fail-closed) rather than passing unscanned.
    pub radar_path: Option<String>,
    /// Seconds a single radar scan may run before it is killed.
    #[serde(default = "default_radar_timeout_secs")]
    pub radar_timeout_secs: u64,
    /// Permit pickle-family artefacts (`.pt`/`.pth`/`.ckpt`) as run
    /// inputs. Default false: pickle is a code-carrying class and stays
    /// refused until the estate model-gate can scan it.
    #[serde(default)]
    pub allow_pickle_artefacts: bool,
    /// Engines probed by the front desk.
    #[serde(default)]
    pub engines: Vec<EngineConfig>,
    /// GPU idle-gate policy.
    #[serde(default)]
    pub gpu: GpuConfig,
    /// External gate hooks.
    #[serde(default)]
    pub gates: GatesConfig,
    /// Trainer adapter commands.
    #[serde(default)]
    pub adapters: AdaptersConfig,
}

fn default_radar_timeout_secs() -> u64 {
    900
}

impl Default for Config {
    fn default() -> Self {
        Self {
            state_dir: None,
            model_dirs: Vec::new(),
            dataset_roots: Vec::new(),
            radar_path: None,
            radar_timeout_secs: default_radar_timeout_secs(),
            allow_pickle_artefacts: false,
            engines: Vec::new(),
            gpu: GpuConfig::default(),
            gates: GatesConfig::default(),
            adapters: AdaptersConfig::default(),
        }
    }
}

impl Config {
    /// Load configuration.
    ///
    /// `explicit` is the path from `--config`/`TWILIGHT_CONFIG` when one
    /// was given: it must exist and parse. Without an explicit path, the
    /// default location is used when present and defaults apply when not.
    pub fn load(explicit: Option<&Path>) -> TwResult<Config> {
        let (path, required) = match explicit {
            Some(path) => (path.to_path_buf(), true),
            None => (default_config_path(), false),
        };
        if !path.exists() {
            if required {
                return Err(TwError::new(
                    "TW-CONFIG",
                    format!("config file not found: {}", path.display()),
                ));
            }
            return Ok(Config::default());
        }
        let metadata = std::fs::metadata(&path)?;
        if metadata.len() > CONFIG_BYTES_MAX {
            return Err(TwError::new("TW-CONFIG", "config file exceeds size bound"));
        }
        let text = std::fs::read_to_string(&path)?;
        let config: Config = toml::from_str(&text)
            .map_err(|err| TwError::new("TW-CONFIG", format!("config parse failed: {err}")))?;
        config.validate()?;
        Ok(config)
    }

    fn validate(&self) -> TwResult<()> {
        if self.gpu.device_index == self.gpu.protected_device_index {
            return Err(TwError::new(
                "TW-CONFIG",
                "gpu.device_index must differ from gpu.protected_device_index",
            ));
        }
        if self.gpu.idle_samples == 0 || self.gpu.idle_samples > 600 {
            return Err(TwError::new(
                "TW-CONFIG",
                "gpu.idle_samples out of range 1..=600",
            ));
        }
        if self.radar_timeout_secs == 0 || self.radar_timeout_secs > 3_600 {
            return Err(TwError::new(
                "TW-CONFIG",
                "radar_timeout_secs out of range 1..=3600",
            ));
        }
        for engine in &self.engines {
            if !matches!(
                engine.kind.as_str(),
                "ollama" | "openai" | "llamacpp" | "vllm"
            ) {
                return Err(TwError::new(
                    "TW-CONFIG",
                    format!("engine {} has unknown kind {}", engine.name, engine.kind),
                ));
            }
            if !engine.base_url.starts_with("http://") {
                return Err(TwError::new(
                    "TW-CONFIG",
                    format!(
                        "engine {} base_url must be http:// (local engines)",
                        engine.name
                    ),
                ));
            }
        }
        Ok(())
    }

    /// The resolved state directory (`~` expanded).
    pub fn state_dir(&self) -> PathBuf {
        match &self.state_dir {
            Some(dir) => expand_home(dir),
            None => expand_home("~/.local/share/twilight"),
        }
    }

    /// Resolved model census roots (`~` expanded).
    pub fn model_dirs(&self) -> Vec<PathBuf> {
        self.model_dirs.iter().map(|dir| expand_home(dir)).collect()
    }

    /// Resolved dataset roots (`~` expanded).
    pub fn dataset_roots(&self) -> Vec<PathBuf> {
        self.dataset_roots
            .iter()
            .map(|dir| expand_home(dir))
            .collect()
    }

    /// Resolved gguf-radar path, when configured.
    pub fn radar_path(&self) -> Option<PathBuf> {
        self.radar_path.as_ref().map(|path| expand_home(path))
    }
}

/// The default config location: `~/.config/twilight/twilight.toml`.
pub fn default_config_path() -> PathBuf {
    expand_home("~/.config/twilight/twilight.toml")
}

/// Expand a leading `~` against `$HOME`. Other paths pass through.
pub fn expand_home(path: &str) -> PathBuf {
    if let Some(rest) = path.strip_prefix("~/")
        && let Ok(home) = std::env::var("HOME")
    {
        return PathBuf::from(home).join(rest);
    }
    PathBuf::from(path)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unknown_key_is_refused() {
        let parsed: Result<Config, _> = toml::from_str("bogus_key = 1\n");
        assert!(parsed.is_err());
    }

    #[test]
    fn protected_device_collision_is_refused() {
        let parsed: Config = toml::from_str(
            "[gpu]\ndevice_index = 1\nprotected_device_index = 1\n\
             idle_util_max_pct = 10\nidle_samples = 6\nidle_interval_secs = 10\n\
             job_deadline_secs = 60\n",
        )
        .expect("toml parses");
        assert!(parsed.validate().is_err());
    }

    #[test]
    fn defaults_are_fail_closed_for_datasets_and_pickle() {
        let config = Config::default();
        assert!(config.dataset_roots.is_empty());
        assert!(!config.allow_pickle_artefacts);
        assert!(config.radar_path.is_none());
    }
}
