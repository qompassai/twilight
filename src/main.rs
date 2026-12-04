//! Twilight binary entry point.
//!
//! Faces: the MCP server over stdio (default), the terminal UI
//! (`--tui`), and the detached job runner (`job-runner --job <id>`),
//! spawned by the server for fine-tune jobs. `--version` prints the
//! crate version; the version of record lives in `CITATION.cff` and a
//! contract test keeps every surface in agreement with it.

#![forbid(unsafe_code)]

use std::path::PathBuf;
use std::process::ExitCode;
use std::sync::Arc;

use twilight::errors::{TwError, TwResult};
use twilight::{AppState, jobs, server, tui};

fn usage() -> &'static str {
    "usage: twilight [--config <path>] [--tui] [--version] [job-runner --job <id>]"
}

fn run(argv: &[String]) -> TwResult<ExitCode> {
    let mut config_path: Option<PathBuf> = None;
    let mut want_tui = false;
    let mut job_id: Option<String> = None;
    let mut idx = 0;
    while idx < argv.len() {
        match argv[idx].as_str() {
            "--version" => {
                println!("twilight {}", env!("CARGO_PKG_VERSION"));
                return Ok(ExitCode::SUCCESS);
            }
            "--tui" => want_tui = true,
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
