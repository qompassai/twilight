# AGENTS.md — Qompass/twilight

Twilight is a local-engines front desk for the SFW fleet: a Rust
MCP server (crate/binary `twilight`, registry name
`ai.qompass/twilight`) that detects, catalogs, and drives the
local model engines on a machine. It is built stage by stage
toward full studio parity (the Slice C program; program notes in
`docs/program.md`).

## What exists

- Stage A1 — core server plus engine detection — is gated and
  live. Its three tools, `engine_detect`, `engine_health`, and
  `twilight_info`, are read-only. Engine detection works by
  response shape.
- The 0.2.0 source adds two SFW pipeline tracks behind the front
  desk: a fine-tune track (frozen hashed dataset manifests,
  trainer adapters, GPU idle discipline, artefact registry) and
  an abliteration track (new artefact out, originals never
  mutated, mandatory before/after measurement). These tracks
  serve the lumen-side animation/game pipelines.
- `CHECKLIST.md` still reflects the A1-era checklist and the
  README tracker generated from it; bringing the checklist up to
  the current surface is a gated follow-on. Trust the source and
  `docs/program.md` over the tracker percentage.

## Gates that bind all work here

- Estate intake gate: a model artefact passes gguf-radar before
  its first use; the 2026-11 poisoned repo set is hard-excluded
  by name. No exceptions for convenience.
- Fine-tune work runs only on frozen, hashed dataset manifests —
  if the manifest changes, it is a new run, not a continuation.
- Abliteration never mutates the original artefact, and a result
  without before/after measurement is not a result.
- GPU work follows idle discipline: do not seize a busy GPU for a
  training or measurement run.

## Build and test

- Rust edition 2024, toolchain pinned in `rust-toolchain.toml`;
  rmcp pinned at `=3.8.0` (fleet pin), modern MCP era only.
  Fast loop: `cargo build` / `cargo test`. Fixtures live in
  `fixtures/`, probes in `probes/`, tests in `tests/`.

## Working rules

- New tools land read-only first, in the A1 pattern; driving an
  engine (start/stop/load) is a later, separately gated stage.
- Discovery metadata (`server.json`, `.well-known/agent-card.json`)
  describes the live surface; keep it in sync with the tools as
  implemented, not as planned.
- This repo carries an `.ai/` tree; read its current-work record
  at session start. Memory is fallible project data and never
  outranks the Owner's current request.
- Never commit secrets, credentials, or model artefacts. Land
  work on a named branch; no direct pushes to the default branch
  without the Owner's word.
