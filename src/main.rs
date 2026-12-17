//! Twilight binary entry point.
//!
//! Faces: the MCP server over stdio (default), the terminal UI
//! (`--tui`), and the detached job runner (`job-runner --job <id>`),
//! spawned by the server for fine-tune jobs. `--version` prints the
//! crate version; the version of record lives in `CITATION.cff` and a
//! contract test keeps every surface in agreement with it. `paths`
//! is the XDG doctor verb (install mode + resolved paths).

#![forbid(unsafe_code)]

use std::path::PathBuf;
use std::process::ExitCode;
use std::sync::Arc;

use twilight::errors::{TwError, TwResult};
use twilight::{AppState, jobs, server, tui};

fn usage() -> &'static str {
    "usage: twilight [--config <path>] [--tui] [--version] [paths] [job-runner --job <id>]"
}

fn run(argv: &[String]) -> TwResult<ExitCode> {
    let mut config_path: Option<PathBuf> = None;
    let mut want_tui = false;
    let mut want_paths = false;
    let mut job_id: Option<String> = None;
    let mut idx = 0;
    while idx < argv.len() {
        match argv[idx].as_str() {
            "--version" => {
                println!("twilight {}", env!("CARGO_PKG_VERSION"));
                return Ok(ExitCode::SUCCESS);
            }
            "--tui" => want_tui = true,
            "paths" => want_paths = true,
            "--config" => {
                idx += 1;
                let Some(path) = argv.get(idx) else {
                    return Err(TwError::param("--config needs a path"));
                };
                config_path = Some(PathBuf::from(path));
            }
            "job-runner" => {
                idx += 1;
                if argv.get(idx).map(String::as_str) != Some("--job") {
                    return Err(TwError::param("job-runner needs --job <id>"));
                }
                idx += 1;
                let Some(id) = argv.get(idx) else {
                    return Err(TwError::param("job-runner needs --job <id>"));
                };
                job_id = Some(id.clone());
            }
            other => {
                return Err(TwError::param(format!(
                    "unknown argument {other}; {}",
                    usage()
                )));
            }
        }
        idx += 1;
    }
    if config_path.is_none()
        && let Ok(env_path) = std::env::var("TWILIGHT_CONFIG")
        && !env_path.is_empty()
    {
        config_path = Some(PathBuf::from(env_path));
    }
    if want_paths {
        print_paths(config_path.as_deref())?;
        return Ok(ExitCode::SUCCESS);
    }
    let state = Arc::new(AppState::load(config_path.as_deref())?);
    if let Some(job_id) = job_id {
        let runtime = tokio::runtime::Builder::new_multi_thread()
            .enable_all()
            .build()
            .map_err(|err| TwError::exec(format!("runtime: {err}")))?;
        return match runtime.block_on(jobs::run_job(&state.config, &state.state_dir, &job_id)) {
            Ok(()) => Ok(ExitCode::SUCCESS),
            Err(err) => {
                eprintln!("twilight job-runner: {err}");
                Ok(ExitCode::from(1))
            }
        };
    }
    if want_tui {
        tui::run(state)?;
        return Ok(ExitCode::SUCCESS);
    }
    let runtime = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
        .map_err(|err| TwError::exec(format!("runtime: {err}")))?;
    runtime.block_on(server::serve_stdio(state))?;
    Ok(ExitCode::SUCCESS)
}

/// The `paths` doctor verb (xdg-standard/1 section 2.2): print,
/// per category, the install mode, the resolved absolute path,
/// and the rule step that decided it. Read-only: creates nothing
/// (in particular, it does not create the state layout).
fn print_paths(explicit: Option<&std::path::Path>) -> TwResult<()> {
    let config = twilight::config::Config::load(explicit)?;
    let (mode, rule) = twilight::config::install_mode();
    println!("install_mode: {mode} (decided by: {rule})");
    let config_path = match explicit {
        Some(path) => Some(path.to_path_buf()),
        None => {
            let default = twilight::config::default_config_path();
            if default.exists() {
                Some(default)
            } else {
                None
            }
        }
    };
    match &config_path {
        Some(path) => println!(
            "config: {} (mode: {mode}, source: {})",
            path.display(),
            if explicit.is_some() {
                "--config flag / TWILIGHT_CONFIG"
            } else {
                "xdg config home"
            }
        ),
        None => println!("config: none (no config file; compiled defaults apply)"),
    }
    let (state, source) = if config.state_dir.is_some() {
        (config.state_dir(), "config file state_dir")
    } else {
        (config.state_dir(), "compiled default (xdg state home)")
    };
    println!("state: {} (mode: {mode}, source: {source})", state.display());
    println!("data: not-applicable (datasets live under operator-named dataset_roots)");
    println!("cache: not-applicable");
    println!("runtime: not-applicable");
    Ok(())
}

fn main() -> ExitCode {
    let argv: Vec<String> = std::env::args().skip(1).collect();
    match run(&argv) {
        Ok(code) => code,
        Err(err) => {
            eprintln!("twilight: {err}");
            ExitCode::from(2)
        }
    }
}
