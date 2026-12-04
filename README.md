# twilight

A local-engines front desk: a Rust MCP server that detects, catalogs,
and drives the local model engines on a machine — built stage by stage
toward full studio parity (the Slice C program). Stage A1 (core server
+ engine detection) is gated and live on the estate workstation; the
three A1 tools (`engine_detect`, `engine_health`, `twilight_info`)
are read-only.

## Progress

<!-- tracker:start -->
![twilight progress tracker](assets/tracker.svg)

**22% — 6 of 27 gates closed — updated 2026-10-21.**
Full record: [CHECKLIST.md](CHECKLIST.md) — every item traces to a stage gate in the program documents; the bar moves only on gated evidence.
<!-- tracker:end -->

Progress here is tracked from ideation to the finished 1.0 and
beyond: each checklist item is a stage gate from the program
documents, and it closes only on verified evidence.

## Status of the source

As of 0.2.0 (2026-12-03) the source lives in this repo: the A1 front
desk (engine detection by response shape, health, info) plus the two
SFW pipeline tracks — a gated fine-tune track (frozen hashed dataset
manifests, trainer adapters, GPU idle discipline, artefact registry)
and an abliteration track (new artefact out, originals never mutated,
mandatory before/after measurement) — behind the estate intake gate
(gguf-radar before first use; the 2026-11 poisoned set hard-excluded).
Program notes: [docs/program.md](docs/program.md). The progress
tracker above still reflects the A1-era checklist; bringing
CHECKLIST.md up to the 0.2.0 surface is a gated follow-on.

## License

Apache-2.0 — see [LICENSE](LICENSE).
