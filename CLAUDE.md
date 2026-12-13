# CLAUDE.md — Qompass/twilight

`AGENTS.md` in this repo is the primary instruction file — the
A1 front desk, the fine-tune and abliteration tracks, and the
intake/provenance/measurement gates all live there. Read it
first, together with `docs/program.md` and the `.ai/`
current-work record at session start. This file only adds
Claude Code notes specific to twilight.

## Claude Code notes

- Engine detection is by response shape, not by port or process
  name guessing: when extending detection, add a fixture under
  `fixtures/` and a probe case rather than special-casing one
  machine's layout.
- Version skew is present in the repo's own metadata
  (`server.json` and the agent card say 0.3.0; `Cargo.toml` says
  0.2.0). Do not silently "fix" it as a side edit — flag it, and
  let the release process reconcile the discovery metadata
  against the live surface.
- A fine-tune or abliteration run is a gated stage, not a side
  effect of a coding task: frozen manifest, intake scan, and
  measurement plan first, GPU time second.
- Twilight is SFW-fleet infrastructure. Do not route NTRanch-lane
  artefacts, datasets, or records through its tracks.
