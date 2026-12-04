//! The terminal UI: the same front desk, by hand.
//!
//! Dual-usability is an estate doctrine: everything the MCP surface
//! exposes for reading, the TUI shows; the mutating acts stay explicit
//! commands on the MCP side and in the job runner, and the TUI says so.
//! Rendering is a pure function (`render_lines`) over a snapshot, so
//! the layout is unit-tested without a terminal; the event loop is a
//! thin shell over it.
//!
//! Keys: `j`/`k` or arrows scroll, `r` refreshes the snapshot,
//! `q` or Esc quits.

use std::io::Write;
use std::sync::Arc;
use std::time::Duration;

use crossterm::event::{self, Event, KeyCode, KeyEvent};
use crossterm::terminal::{
    EnterAlternateScreen, LeaveAlternateScreen, disable_raw_mode, enable_raw_mode,
};
use crossterm::{cursor, execute, terminal};

use crate::AppState;
use crate::census;
use crate::errors::TwResult;
use crate::jobs;
use crate::registry;

/// A point-in-time view of everything the TUI shows.
#[derive(Debug, Default)]
pub struct Snapshot {
    /// Header lines (identity, state dir).
    pub header: Vec<String>,
    /// Front-desk lines (engines as configured, census tallies).
    pub front_desk: Vec<String>,
    /// Track posture lines (adapters, gates, GPU policy).
    pub tracks: Vec<String>,
    /// Record lines (recent jobs and artefacts).
    pub records: Vec<String>,
}

/// Build a snapshot from live state. Disk reads only — engine probing
/// belongs to the MCP surface, and the TUI labels its census as such.
pub fn snapshot(state: &AppState) -> Snapshot {
    let config = &state.config;
    let mut snap = Snapshot {
        header: vec![
            format!(
                "twilight {} — local-engines front desk",
                env!("CARGO_PKG_VERSION")
            ),
            format!("state: {}", state.state_dir.display()),
        ],
        ..Snapshot::default()
    };
    snap.front_desk.push(format!(
        "engines configured: {} (probe them via the MCP engine_detect tool)",
        config.engines.len()
    ));
    for engine in &config.engines {
        snap.front_desk.push(format!(
            "  {} [{}] {}",
            engine.name, engine.kind, engine.base_url
        ));
    }
    for dir in config.model_dirs() {
        match census::census_dir(&dir) {
            Ok((reports, truncated)) => {
                let excluded = reports
                    .iter()
                    .filter(|r| r.intake_state == "hard-excluded")
                    .count();
                let unscanned = reports
                    .iter()
                    .filter(|r| r.intake_state == "unscanned")
                    .count();
                snap.front_desk.push(format!(
                    "census {}: {} artefacts, {} unscanned GGUF, {} hard-excluded{}",
                    dir.display(),
                    reports.len(),
                    unscanned,
                    excluded,
                    if truncated {
                        " (truncated at bound)"
                    } else {
                        ""
                    }
                ));
            }
            Err(err) => {
                snap.front_desk
                    .push(format!("census {}: {}", dir.display(), err.message));
            }
        }
    }
    snap.tracks.push(format!(
        "adapters: torch_script {} · ai_toolkit {}",
        configured(config.adapters.torch_script_command.is_some()),
        configured(config.adapters.ai_toolkit_command.is_some())
    ));
    snap.tracks.push(format!(
        "gates: g-ident {} · media-qa {} · gguf-radar {}",
        configured(config.gates.g_ident_command.is_some()),
        configured(config.gates.media_qa_command.is_some()),
        configured(config.radar_path.is_some())
    ));
    snap.tracks.push(format!(
        "gpu: device {} (protected {}), idle at <= {}% for {} samples",
        config.gpu.device_index,
        config.gpu.protected_device_index,
        config.gpu.idle_util_max_pct,
        config.gpu.idle_samples
    ));
    snap.tracks.push(
        "acts: freeze datasets and run jobs from the MCP track tools; this desk is read-only"
            .to_owned(),
    );
    let (job_ids, job_total) = jobs::list_job_ids(&state.state_dir, 0, 20);
    snap.records.push(format!("jobs: {job_total} total"));
    for id in &job_ids {
        if let Ok(job) = jobs::load_job(&state.state_dir, id) {
            snap.records.push(format!(
                "  {} — {} ({})",
                job.job_id, job.state, job.created_utc
            ));
        }
    }
    let (artefact_ids, artefact_total) = registry::list_ids(&state.state_dir, 0, 20);
    snap.records
        .push(format!("artefacts: {artefact_total} total"));
    for id in &artefact_ids {
        if let Ok(record) = registry::load(&state.state_dir, id) {
            snap.records.push(format!(
                "  {}… — {} ({})",
                &record.id[..12.min(record.id.len())],
                record.kind,
                record.created_utc
            ));
        }
    }
    snap
}

fn configured(yes: bool) -> &'static str {
    if yes { "configured" } else { "NOT CONFIGURED" }
}

/// Render a snapshot to plain lines, clipped to `width`. Pure.
pub fn render_lines(snap: &Snapshot, width: u16) -> Vec<String> {
    let width = usize::from(width.max(20));
    let mut lines = Vec::new();
    let mut push = |line: &str| {
        if line.chars().count() > width {
            lines.push(line.chars().take(width).collect());
        } else {
            lines.push(line.to_owned());
        }
    };
    for line in &snap.header {
        push(line);
    }
    push("");
    push("FRONT DESK");
    for line in &snap.front_desk {
        push(line);
    }
    push("");
    push("TRACKS");
    for line in &snap.tracks {
        push(line);
    }
    push("");
    push("RECORDS");
    for line in &snap.records {
        push(line);
    }
    push("");
    push("[j/k] scroll · [r] refresh · [q] quit");
    lines
}

/// Run the TUI until the user quits.
pub fn run(state: Arc<AppState>) -> TwResult<()> {
    let mut snap = snapshot(&state);
    let mut stdout = std::io::stdout();
    enable_raw_mode()?;
    execute!(stdout, EnterAlternateScreen)?;
    let mut scroll = 0usize;
    let result = loop {
        let (width, height) = terminal::size().unwrap_or((80, 24));
        // A pty can report 0x0; an empty viewport would draw nothing.
        let width = if width == 0 { 80 } else { width };
        let height = if height == 0 { 24 } else { height };
        let lines = render_lines(&snap, width);
        let viewport = usize::from(height);
        scroll = scroll.min(lines.len().saturating_sub(1));
        let mut frame = String::new();
        for line in lines.iter().skip(scroll).take(viewport) {
            frame.push_str(line);
            frame.push_str("\r\n");
        }
        let drawn = execute!(
            stdout,
            cursor::MoveTo(0, 0),
            terminal::Clear(terminal::ClearType::All)
        )
        .and_then(|()| stdout.write_all(frame.as_bytes()))
        .and_then(|()| stdout.flush());
        if let Err(err) = drawn {
            break Err(err);
        }
        match event::poll(Duration::from_millis(500)) {
            Ok(true) => match event::read() {
                Ok(Event::Key(KeyEvent { code, .. })) => match code {
                    KeyCode::Char('q') | KeyCode::Esc => break Ok(()),
                    KeyCode::Char('j') | KeyCode::Down => {
                        scroll = scroll.saturating_add(1);
                    }
                    KeyCode::Char('k') | KeyCode::Up => {
                        scroll = scroll.saturating_sub(1);
                    }
                    KeyCode::Char('r') => {
                        snap = snapshot(&state);
                    }
                    _ => {}
                },
                Ok(_) => {}
                Err(err) => break Err(err),
            },
            Ok(false) => {}
            Err(err) => break Err(err),
        }
    };
    let _ = execute!(stdout, LeaveAlternateScreen);
    let _ = disable_raw_mode();
    match result {
        Ok(()) => Ok(()),
        Err(err) => Err(crate::errors::TwError::exec(err.to_string())),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn render_is_deterministic_and_clipped() {
        let mut snap = Snapshot::default();
        snap.header.push("twilight test".to_owned());
        snap.front_desk.push("x".repeat(200));
        let lines = render_lines(&snap, 40);
        assert!(lines.iter().all(|line| line.chars().count() <= 40));
        assert_eq!(lines, render_lines(&snap, 40));
        assert!(lines.iter().any(|line| line == "FRONT DESK"));
    }
}
