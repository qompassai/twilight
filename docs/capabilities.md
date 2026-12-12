# Capability doc — twilight

- **Server:** twilight 0.3.0 installed / 0.2.0 on main (`ai.qompass/twilight`)
- **Implementation:** rmcp (`rmcp =3.8.0`, `src/server.rs`)
- **Protocol era:** 2026-07-28
- **Transport:** stdio
- **Surface of record:**
  - The installed server at `/opt/twilight/bin/twilight` (sha256 `dfd60e67…`, built from branch `pax/twilight-apps-20261209` @ `f0197b7`)
  - This repo's source at `main` @ `aa4f974` — the doc's base
  - Gunsmith specs at `/opt/twilight/specs/` (generated 2026-12-11 from source commit `b73f6ac`)
- **Probe basis:** LIVE — `server/discover`, `tools/list`, `prompts/list`, `resources/list`, `resources/templates/list`, and a read-only `twilight_info` call against the installed server, 2026-12-11
- **Installed-vs-main divergence (read this first):**
  - The installed binary is version **0.3.0** from the Apps branch; `main` is version **0.2.0** (`Cargo.toml` on `main`).
  - The installed server declares the `io.modelcontextprotocol/ui` extension, a `resources` capability, and the `ui://twilight/engine-model-board` board resource; `main`'s `get_info` (`src/server.rs`) enables **tools only** — a rebuild from `main` silently drops all three.
  - The installed `instructions` string (615 chars) carries a gate-stack paragraph that `main`'s shorter string (294 chars) does not.
  - The 12 tool names, descriptions, schemas, and annotations are the same on both, verified live against the installed server and in `main`'s `tools()` in `src/server.rs`.
  - Where live and `main` differ below, the live installed surface governs and the divergence is named.
- **Evidence rule:** every claim below traces to that live probe or to source in this tree — file named where it matters.
- **Scope:** this doc is descriptive and prescriptive only; it changes no code.

---

## Format spec — the fixed section set for every fleet capability doc

- Every fleet MCP server carries one capability doc in its repo's docs, following this exact section set, in this order:
  - **0. Header**
    - Server name, version, registry name, implementation, protocol era, transport
    - The surface of record (installed binary / card / specs) and the date of the probe the doc rests on
    - Example:
    ```markdown
    # Capability doc — twilight

    - **Server:** twilight 0.3.0 installed / 0.2.0 on main (`ai.qompass/twilight`)
    - **Implementation:** rmcp
    - **Protocol era:** 2026-07-28
    - **Transport:** stdio
    - **Surface of record:** the installed server at `/opt/twilight/bin/twilight` (probe date 2026-12-11)
    ```
  - **1. Instructions**
    - The server's `instructions` string, drafted to the surveyed pattern (see the fleet instructions survey)
    - First line ≤ 250 chars carrying the key rule (some clients show only the first 250 chars of a deferred server's first line)
    - Call rules paired with skip rules
    - Failure behaviour stated
    - Total ≤ 2,048 chars (the known client truncation ceiling)
    - The doc prints the string verbatim and its two counts
    - Example (excerpt — the string as entered, first and last lines shown):
    ```json
    "instructions": "Use twilight for local engines, model artefacts, and gated fine-tune/abliteration tracks: census first (twilight_info, engine_detect, model_census), plan with track_plan, and never queue a run whose inputs you have not verified.\n…\nJob ids and artefact ids (sha256) come only from run/list results — never invent or approximate one."
    ```
  - **2. Capability declarations**
    - Field by field, alphabetical (completions, experimental, extensions, logging, prompts, resources, tools)
    - Current declaration (from a live discover/probe or the code)
    - Recommended declaration
    - The behaviour that backs it — or why it stays undeclared
    - No recommended declaration without the behaviour that backs it
    - Example (one field, entered as twilight enters it):
    ```json
    "tools": {}
    ```
    - Example (the field's doc entry):
    ```markdown
    - **Current:** declared `{}`
    - **Recommended:** keep `{}`
    - **Why:** 12 tools served from compiled-in definitions (`tools()` in `src/server.rs`); no `listChanged` (the list is static per build).
    ```
  - **3. Per-tool annotations**
    - A table over *every* tool from a live `tools/list`
    - The four hints (readOnly, destructive, idempotent, openWorld)
    - Current value (or "unset → spec default") and recommended value
    - Each justified by what the tool does in code
    - The meaning of each hint, with its spec citation
    - Example (one tool's row, and the profile it comes from):
    ```markdown
    | engine_detect | T | F | T | F | Probes every configured engine and classifies by response shape. |
    ```
    ```json
    "annotations": { "readOnlyHint": true, "destructiveHint": false, "idempotentHint": true, "openWorldHint": false }
    ```
  - **4. Completions candidates**
    - Which prompt arguments / resource-template variables should complete, and from which server-held set
    - If no surface exists where completions apply, the doc says so plainly, with the evidence
    - Example (the exchange a candidate would serve):
    ```json
    → { "method": "completion/complete",
        "params": {
          "ref": { "type": "ref/prompt", "name": "census" },
          "argument": { "name": "engine", "value": "oll" } } }

    ← { "result": { "completion": {
          "values": ["ollama"],
          "total": 1, "hasMore": false } } }
    ```
    - Example (the no-surface verdict, as twilight's doc states it):
    ```markdown
    - **Verdict: none.** Live probes return `prompts: []` and `resourceTemplates: []`, and the single resource is a fixed URI with no template variables — there is no argument surface a `completion/complete` handler could serve.
    ```
  - **5. Structured-output candidates**
    - Which tools should declare `outputSchema` and return `structuredContent` (schema shape sketched for the top candidates)
    - Which stay text, and why
    - Example (one candidate's declaration):
    ```json
    "outputSchema": { "type": "object", "properties": { "job_id": { "type": "string" } }, "required": ["job_id"] }
    ```
  - **6. Gaps summary**
    - The delta between current and recommended, ordered by value
    - The implementation backlog this doc creates
    - Example (one gap entry):
    ```markdown
    - **1. `instructions` is one 615-char paragraph with no skip rules and no failure behaviour.**
      - A deferred client truncating at 250 chars cuts the string mid-sentence, before the gate-stack rule lands.
      - Fix: set the §1 redraft in `get_info`. One string, no surface change.
    ```

---

## 1. Instructions

- **Current state: present, but under-specified — and divergent.**
  - Live `server/discover` against the installed server returns an `instructions` string of **615 chars on one line** (so its first line is also 615 chars, over the 250-char deferred-client window — truncation lands mid-sentence, inside the front-desk description, before the gate-stack rule).
  - In `main`'s source, `get_info` (`src/server.rs`, `impl ServerHandler for TwilightServer`) sets a **294-char** string covering only the front-desk / track / record grouping — no gate-stack paragraph at all.
  - Neither version states skip rules, failure behaviour, or id discipline.
- **Counts (draft below):** 1,538 chars total; first line 228 chars.
- **Cite:** [MCP schema — `instructions` on the discover/initialize result](https://modelcontextprotocol.io/specification/2026-07-28/schema)
- **What you enter (DRAFT ONLY — not landed):**

```json
"instructions": "Use twilight for local engines, model artefacts, and gated fine-tune/abliteration tracks: census first (twilight_info, engine_detect, model_census), plan with track_plan, and never queue a run whose inputs you have not verified.\nTwilight is the SFW fleet's local-engines front desk. Front-desk tools (twilight_info, engine_detect, engine_health, model_census, track_plan) are read-only; record tools (job_list, job_status, artefact_list, artefact_verify) inspect and re-verify what the tracks produced.\nFreeze data before training: dataset_manifest_create first, then finetune_run with that manifest_hash — the manifest is re-verified live and the base artefact must pass intake. For abliteration_run, name direction_path, direction_source, and output_name; the original is never mutated.\nRegistration sits behind the adapter gate stack: the produced artefact is scanned (leg 1), a declared base_pin_sha256 is compared at registration (leg 2), and serving eligibility is computed from gate verdicts (leg 3). An artefact without a qualifying battery registers UNGATED, never eligible — never report UNGATED as servable.\nDo not call twilight for hosted/remote models, general inference, or questions the working tree already answers; use the read tools instead of a run tool when you only need state.\nRead every refusal by name and stop: a blocked scan, a pin mismatch, or a failed intake is the gate working, not an error to route around. Job ids and artefact ids (sha256) come only from run/list results — never invent or approximate one."
```

- **Drafting notes:**
  - The draft keeps the installed string's gate-stack paragraph (legs 1–3, UNGATED-never-eligible) and adds what both current strings lack: the census-before-run order, the manifest-freeze precondition, skip rules, refusal behaviour, and id discipline.
  - The draft describes the surface both builds share (the same 12 tools); landing it on `main` also closes the instructions half of the installed-vs-main divergence in the header.

## 2. Capability declarations

- **Source:** the live `server/discover` result (installed server, 2026-12-11).
- **Current declarations, as returned:**

```json
"capabilities": {
  "extensions": { "io.modelcontextprotocol/ui": { "mimeTypes": ["text/html;profile=mcp-app"] } },
  "resources": {},
  "tools": {}
}
```

- **Net:**
  - The installed declared set is honest and backed (see per-field entries).
  - On `main`, only `tools` is declared — `get_info` builds `ServerCapabilities::builder().enable_tools()` only. The extensions/resources entries below are therefore also a landing item for the Apps branch, named as gap 3 in §6.

### completions

- **Current:** undeclared
- **Recommended:** stay undeclared
- **Why:**
  - No surface exists for completions to attach to: live `prompts/list` returns `[]` and `resources/templates/list` returns `[]` (see §4).
  - Declaring it would promise a handler with nothing to complete.
- **Cite:** [MCP — Completion](https://modelcontextprotocol.io/specification/2026-07-28/server/utilities/completion)
- **What you enter** (only if a surface existed — twilight enters nothing):

```json
"completions": {}
```

### experimental

- **Current:** undeclared
- **Recommended:** stay undeclared
- **Why:**
  - The server offers no experimental, non-standard capability.
  - Everything it does is in the era's core surface or the one declared extension.
- **Cite:** [MCP schema — `experimental` capability map](https://modelcontextprotocol.io/specification/2026-07-28/schema)
- **What you enter** (twilight enters nothing):

```json
"experimental": {}
```

### extensions

- **Current:** `io.modelcontextprotocol/ui` with `mimeTypes: ["text/html;profile=mcp-app"]` (live, installed only)
- **Recommended:** keep, unchanged — and land the backing branch so `main` declares it too
- **Why:**
  - Backed in the installed build: `src/app.rs` (Apps branch) serves the engine/model board as the `ui://twilight/engine-model-board` resource, and `engine_detect`'s live tool definition carries the `_meta.ui.resourceUri` link.
  - Verified live: the resource is in `resources/list` and the link is on the tool.
  - Not backed on `main`: no `src/app.rs`, no extension declaration — see the header divergence.
- **Cite:** [MCP — Extensions overview](https://modelcontextprotocol.io/extensions/overview)
- **What you enter:**

```json
"extensions": { "io.modelcontextprotocol/ui": { "mimeTypes": ["text/html;profile=mcp-app"] } }
```

### logging

- **Current:** undeclared
- **Recommended:** stay undeclared
- **Why:**
  - The server emits no `notifications/message` on the probed surface.
  - Logging is also deprecated in the 2026-07-28 era.
  - Nothing to declare.
- **Cite:** [MCP — Logging](https://modelcontextprotocol.io/specification/2026-07-28/server/utilities/logging)
- **What you enter** (twilight enters nothing):

```json
"logging": {}
```

### prompts

- **Current:** undeclared
- **Recommended:** stay undeclared
- **Why:**
  - The server defines no prompts (live `prompts/list` → `[]`).
  - Its guidance to callers belongs in `instructions` (§1), not in prompt templates it does not have.
- **Cite:** [MCP — Prompts](https://modelcontextprotocol.io/specification/2026-07-28/server/prompts)
- **What you enter** (twilight enters nothing):

```json
"prompts": { "listChanged": false }
```

### resources

- **Current:** declared `{}` (live, installed only)
- **Recommended:** keep `{}` — and land the backing branch so `main` declares it too
- **Why:**
  - Backed in the installed build: `resources/list` returns exactly one resource (the Apps board) rendered from live engine/census/registry/job state; the board's own description names the six text tools carrying the same data.
  - No `subscribe` — no resource-update notifications exist.
  - No `listChanged` — the list is one static entry per build; both flags correctly absent.
  - Not declared on `main` — see the header divergence.
- **Cite:** [MCP — Resources](https://modelcontextprotocol.io/specification/2026-07-28/server/resources)
- **What you enter:**

```json
"resources": {}
```

### tools

- **Current:** declared `{}`
- **Recommended:** keep `{}`
- **Why:**
  - Backed: 12 tools served from compiled-in definitions (`tools()` in `src/server.rs`, on both `main` and the installed build).
  - No `listChanged` — the tool list cannot change within a build, so the flag's absence is accurate.
- **Cite:** [MCP — Tools](https://modelcontextprotocol.io/specification/2026-07-28/server/tools)
- **What you enter:**

```json
"tools": {}
```

## 3. Per-tool annotations

- **Source:** live `tools/list` against the installed server — **12 tools**, and every one carries all four hints explicitly; twilight sets annotations from birth.
- **In source:** two blanket profiles in `src/server.rs` (present on `main` and in the installed build):
  - `READ_HINTS` = readOnly T / destructive F / idempotent T, with openWorld hard-coded F in the `tool()` builder
  - `WRITE_HINTS` = F / F / F, openWorld likewise F
- **Defaults:** "spec default" never applies, because nothing is unset.
- **Cite:** [MCP — Tools (annotations)](https://modelcontextprotocol.io/specification/2026-07-28/server/tools)
- **What you enter — the read profile:**

```json
"annotations": { "readOnlyHint": true, "destructiveHint": false, "idempotentHint": true, "openWorldHint": false }
```

- **What you enter — the write profile:**

```json
"annotations": { "readOnlyHint": false, "destructiveHint": false, "idempotentHint": false, "openWorldHint": false }
```

- **What each hint means** (spec wording, [MCP schema — `ToolAnnotations`](https://modelcontextprotocol.io/specification/2026-07-28/schema)):
  - **`readOnlyHint`** — if true, the tool does not modify its environment.
    - Default when omitted: **false**.
    - Cite: [MCP schema — `ToolAnnotations`](https://modelcontextprotocol.io/specification/2026-07-28/schema)
  - **`destructiveHint`** — if true, the tool may perform destructive updates to its environment; if false, the tool performs only additive updates.
    - Meaningful only when `readOnlyHint` is false.
    - Default when omitted: **true**.
    - Cite: [MCP schema — `ToolAnnotations`](https://modelcontextprotocol.io/specification/2026-07-28/schema)
  - **`idempotentHint`** — if true, calling the tool repeatedly with the same arguments will have no additional effect on its environment.
    - Meaningful only when `readOnlyHint` is false.
    - Default when omitted: **false**.
    - Cite: [MCP schema — `ToolAnnotations`](https://modelcontextprotocol.io/specification/2026-07-28/schema)
  - **`openWorldHint`** — if true, the tool may interact with an "open world" of external entities; if false, the tool's domain of interaction is closed.
    - The schema's own example: the world of a web search tool is open, whereas that of a memory tool is not.
    - Default when omitted: **true**.
    - Cite: [MCP schema — `ToolAnnotations`](https://modelcontextprotocol.io/specification/2026-07-28/schema)
  - **Standing caveat (the schema's own note):** all annotation properties are *hints* — they are not guaranteed to faithfully describe tool behaviour, and clients should never make tool-use decisions based on annotations received from untrusted servers.
    - Cite: [MCP — Tools](https://modelcontextprotocol.io/specification/2026-07-28/server/tools)

### Reads

- **Verdict:** the current profile is correct for all nine; no change recommended.
- **Why:** each is a pure read over configured engines, configured directories, or server-held registry/job state, with no side effects — so readOnly T, destructive F, idempotent T, openWorld F is exact. (`engine_detect`/`engine_health` probe only *configured* engines, a closed set, so openWorld F stands.)

| Tool | readOnly | destructive | idempotent | openWorld | Justification (from the tool definitions) |
|---|---|---|---|---|---|
| twilight_info | T | F | T | F | Server identity, version, configuration posture, and tool groups. |
| engine_detect | T | F | T | F | Probes every configured engine; classifies by response shape, never by open port alone. Also carries the board's `_meta.ui` link (not an annotation concern). |
| engine_health | T | F | T | F | Health detail for one configured engine by name. |
| model_census | T | F | T | F | Directory census: kind, size, intake state; nothing hashed or loaded. Bounded and paged. |
| track_plan | T | F | T | F | Step-by-step plan for a track against live configuration; executes nothing. |
| job_status | T | F | T | F | One job's full run record: state, gate verdicts, artefact id, error, log tail. |
| job_list | T | F | T | F | Paged job summaries; total count computed by code. |
| artefact_list | T | F | T | F | Paged registry summaries (kind, path, gate verdicts); total computed by code. |
| artefact_verify | T | F | T | F | Re-verifies a registered artefact's provenance chain link by link; changes nothing. |

### Writes

- **Verdict:** the blanket `WRITE_HINTS` profile (F / F / F / F) is correct for all three; no change recommended.
- **Why:** none of the three overwrites or deletes existing state — `dataset_manifest_create` writes a new hashed record, `finetune_run` queues a new job whose output registers as a new artefact, and `abliteration_run` writes a new artefact under a never-overwriting output name with the original explicitly never mutated. None is idempotent: a repeat creates a second manifest, job, or run.

| Tool | readOnly | destructive | idempotent | openWorld | Justification |
|---|---|---|---|---|---|
| dataset_manifest_create | F | F | F | F | Freezes a dataset directory into a new hashed manifest record; additive only. Root must sit under a configured dataset root; caller attestation recorded verbatim. |
| finetune_run | F | F | F | F | Queues a detached gated job and returns its job id; the produced artefact registers as a new record behind the gate stack. A retry queues a second job. |
| abliteration_run | F | F | F | F | Writes a new artefact (never overwriting, original never mutated); a blocked leg-1 scan refuses registration rather than replacing anything. A retry is a second run. |

- **openWorld F is correct for all 12:** twilight interacts only with its configured engines, directories, and its own state dir, never with an external or open set of entities.

## 4. Completions candidates

- **Verdict: none — plainly, with the evidence.**
- **Why:**
  - Completions attach to prompt arguments and resource-template variables.
  - Live probes of the installed server return `prompts: []` and `resourceTemplates: []`.
  - The single resource is a fixed URI (`ui://twilight/engine-model-board`) with no template variables.
  - There is no argument surface a `completion/complete` handler could serve, so the `completions` capability stays undeclared (§2).
- **The near-miss worth recording:**
  - `engine_health`'s `name` argument and `artefact_verify`'s `id` argument are chosen from server-held sets (configured engine names; registered artefact ids), which *look* like completions candidates.
  - But completions do not apply to tool arguments — only to prompt arguments and resource-template variables.
  - If twilight ever grows prompts (e.g. a "census" prompt taking an engine argument), that argument becomes the first real candidate, completing from the configured engine set.
  - Until then: nothing to build.
- **Cite:** [MCP — Completion](https://modelcontextprotocol.io/specification/2026-07-28/server/utilities/completion)
- **What you enter** (the exchange shape, for when a surface exists — twilight serves none today):

```json
→ { "method": "completion/complete",
    "params": {
      "ref": { "type": "ref/prompt", "name": "census" },
      "argument": { "name": "engine", "value": "oll" } } }

← { "result": { "completion": {
      "values": ["ollama"],
      "total": 1, "hasMore": false } } }
```

## 5. Structured-output candidates

- **The finding:**
  - No tool declares an `outputSchema`, and no probed result returns `structuredContent`.
  - Verified live: the `twilight_info` call returns `content` (one pretty-printed JSON text block) and `isError` only — no `structuredContent` key.
  - In source (`main`, `src/server.rs`): the call wrapper returns `CallToolResult::success(vec![ContentBlock::text(text)])` on success and a text `CallToolResult::error` on failure; there is no structured-content path. The Apps branch adds no `structured_content` either (grep of its `src/server.rs`).
- **Recommendation:** return `structuredContent` alongside the text and declare `outputSchema` — every payload is already a stable, code-computed JSON value serialized into text, so this is emission-plus-declaration work, not new shaping.
- **Cite:** [MCP — Tools (`outputSchema` / `structuredContent`)](https://modelcontextprotocol.io/specification/2026-07-28/server/tools)

- **Candidate 1 — twilight_info** (the posture record every session opens with; shape observed live, field-for-field)
  - **What you enter:**

```json
"outputSchema": { "type": "object", "properties": { "name": { "type": "string" }, "version": { "type": "string" }, "registry_name": { "type": "string" }, "protocol": { "type": "string" }, "config": { "type": "object" }, "intake": { "type": "object" }, "registration": { "type": "object" }, "tool_groups": { "type": "object" } }, "required": ["name", "version"] }
```

- **Candidate 2 — engine_detect / engine_health** (detection state and verdicts are consumed programmatically by gates)
  - **What you enter:**

```json
"outputSchema": { "type": "object", "properties": { "engines": { "type": "array", "items": { "type": "object", "properties": { "name": { "type": "string" }, "state": { "enum": ["detected", "answering-unrecognised", "unreachable"] }, "models": { "type": "array", "items": { "type": "string" } } } } } } }
```

- **Candidate 3 — artefact_list / job_list** (the paged summaries; envelope keys per the tool definitions — paged items plus a code-computed total)
  - **What you enter:**

```json
"outputSchema": { "type": "object", "properties": { "total": { "type": "integer" }, "items": { "type": "array", "items": { "type": "object" } } }, "required": ["total", "items"] }
```

- **Candidate 4 — artefact_verify** (the verdict is the product: a link-by-link provenance result a caller must branch on, not read)
  - **What you enter:**

```json
"outputSchema": { "type": "object", "properties": { "id": { "type": "string" }, "verified": { "type": "boolean" }, "links": { "type": "array", "items": { "type": "object", "properties": { "link": { "type": "string" }, "ok": { "type": "boolean" } } } } } }
```

- **Candidate 5 — finetune_run** (the job id is the entire receipt and the caller's handle for `job_status`)
  - **What you enter:**

```json
"outputSchema": { "type": "object", "properties": { "job_id": { "type": "string" } }, "required": ["job_id"] }
```

- **The remaining tools** (model_census, track_plan, job_status, dataset_manifest_create, abliteration_run):
  - Follow the same pattern at lower urgency — declare once each return shape is pinned from its handler at implementation time. `abliteration_run`'s verdict-bearing response (gate verdicts, UNGATED reason, efficacy flags) is the strongest of this group.
- **What stays text: error results, deliberately.**
  - A refusal is a sentence with a name (a blocked scan, a pin mismatch, a failed intake).
  - Forcing it into a schema would spend the schema budget where no client needs machine shape.
  - The `isError` flag already carries the machine-readable part.

## 6. Gaps summary — the backlog this doc creates, ordered by value

- **1. `instructions` is one 615-char paragraph (installed) / a 294-char paragraph (`main`) — no skip rules, no failure behaviour, no id discipline, and a first line over the 250-char window.**
  - The non-obvious rules (census before runs, manifest freeze before `finetune_run`, UNGATED is never eligible, refusal semantics) are exactly what the field exists to carry; a deferred client truncating the installed string at 250 chars loses the gate-stack rule entirely.
  - Fix: set the §1 redraft (1,538 chars; first line 228) in `get_info`. One string, no surface change. DRAFT ONLY in this doc.
- **2. `outputSchema` declared on 0 of 12 tools and `structuredContent` returned by none, while every payload is already a stable JSON value.**
  - Clients must parse pretty-printed text to branch on gate verdicts, detection states, and job ids — the exact values twilight exists to compute.
  - Fix: emit `structuredContent` in the call wrapper and declare `outputSchema`, verdict-bearing tools first (§5).
- **3. Installed-vs-main divergence: the live 0.3.0 surface exists only on `pax/twilight-apps-20261209`.**
  - `main` (0.2.0) declares tools only, has the shorter instructions, and has no `src/app.rs` — a rebuild from `main` silently drops the board resource, the UI extension, and the gate-stack instructions paragraph while the gunsmith card keeps advertising the 0.3.0 surface.
  - Fix: land the Apps/gate-stack branch (an Owner act, outside this doc), then re-probe and update this doc's header.
- **Everything else probed needs no work:**
  - The capability declarations (installed)
  - All 12 tools' annotations
  - The absence of completions and prompts
