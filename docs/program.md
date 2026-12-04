# Twilight program notes

*What this server is, what it refuses, and what is deliberately not in
it yet. The build record for the tracks lives with the estate; this
document is the in-tree statement of the surface.*

## Domain

Twilight is the SFW fleet's local-engines front desk: one Rust MCP
server (rmcp, modern era only) that detects, catalogs, and drives the
local model engines on a machine — rose is the default engine — and
aligns two model-modification tracks for the lumen-side animation and
game pipelines:

1. **Fine-tune track.** Datasets are frozen into hashed manifests
   (`twilight-dataset-manifest/1`); jobs train through adapters
   (`torch_script`, `ai_toolkit`) behind one interface, wait for the
   GPU idle gate, run declared gate hooks as first-class steps, and
   register every output artefact with its provenance chain (base
   hash, dataset hash, recipe, gate verdicts).
2. **Abliteration track.** Refusal-direction surgery over safetensors
   weights emits a *new* artefact; originals are never mutated.
   Before/after measurement is mandatory: weight-space alignment
   always, behavioural probes (SFW refusal + capability sets in
   `probes/`) whenever the base and candidate models are served under
   declared names. A run whose capability cost exceeds its refusal
   gain is registered with a FAIL verdict and a warning — reported,
   never shipped silently.

Both tracks sit behind the **intake gate**: GGUF artefacts are scanned
by the pinned gguf-radar before first use (exit 0 passes; 2 blocks; 1
blocks — unreadable is fail-closed); the five poisoned 2026-11
repositories and their Ollama mirror are hard-excluded by name pattern
regardless of content; non-GGUF artefacts get hash + format validation.

## Tool surface (12 tools, three groups)

| Group | Tools | Access |
|---|---|---|
| front desk | `twilight_info`, `engine_detect`, `engine_health`, `model_census`, `track_plan` | read |
| tracks | `dataset_manifest_create`, `finetune_run`, `abliteration_run` | write |
| records | `job_status`, `job_list`, `artefact_list`, `artefact_verify` | read |

EFLO basis: the domain is *aligning local models for the SFW
pipelines under gates*. Each tool is one caller question or act in
that domain; the count stays well inside the fleet's 25-tool soft
budget, and growth follows the domain, not convenience. The TUI shows
the same front desk by hand (read-only; acts stay explicit commands).

## Era posture

Protocol 2026-07-28 only. Sessions open with `server/discover`;
legacy `initialize` and any pre-discover call are refused with the
typed UNSUPPORTED_PROTOCOL_VERSION error (-32022). Stdin passes a line
guard (valid JSON, ≤ 1 MiB per line) before the transport sees a byte.
Parameter faults are protocol errors (-32602); domain outcomes ride
`isError` payloads with stable TW-* codes.

## Known gaps, named

- **Model-gate (pickle class).** Pickle-family artefacts refuse by
  default: the estate model-gate that will scan them is still landing.
  A config override exists for deliberate, recorded exceptions.
- **Abliteration v1 scope.** Surgery operates on single-file
  safetensors. GGUF sources pass intake (radar) and are then refused
  for surgery until a GGUF writer lands; directory artefacts likewise.
- **Radar allowlist.** The estate radar has one adjudicated heuristic
  false positive (a vocab-template pattern). Twilight does not apply
  allowlists: a radar block blocks. Adjudication is an Owner act.
- **g-ident thresholds.** Identity distance is recorded raw; a
  PASS/FAIL exists only against a threshold the job itself declares
  (per-production enrolment calibration — no universal threshold
  exists on this estate's material).
- **CHECKLIST.md tracker.** The A1 checklist and its generated tracker
  still describe the documentation-shell record; updating them to the
  0.2.0 surface is a gated follow-on, not part of this build.
