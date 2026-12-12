//! The MCP Apps surface (SEP-1865, `io.modelcontextprotocol/ui`).
//!
//! One read-only App: the engine/model census + gate verdicts
//! board. The server advertises the Apps extension in its
//! capabilities, declares the board as an ordinary `ui://`
//! resource carrying the Apps MIME type, and links it from
//! `engine_detect` via the tool's `_meta.ui.resourceUri`. The
//! HTML is a single self-contained file (no external origins —
//! the resource's `_meta.ui.csp` allows none) rendered at read
//! time from a fresh snapshot of the front-desk and record
//! tools (`engine_detect`, `engine_health`, `model_census`,
//! `artefact_list`, `job_list`, `job_status`).
//!
//! Graceful degradation is structural, not a fallback path:
//! every backing tool keeps returning its complete result as
//! ordinary text whether or not the client declared the
//! extension. The App is an enhancement for hosts that render
//! it, never the only path to the data.
//!
//! Built from the gunsmith pilot pattern of record (branch
//! `pax/gunsmith-apps-pilot-20261209` @ 250f4a0) and the
//! `local-mcp-apps` skill; the wannier template had not landed
//! when this lane was dispatched.

use rmcp::model::{MetaObject, Resource};
use serde_json::{Map, Value, json};

/// The Apps extension identifier (SEP-1865).
pub const UI_EXTENSION_ID: &str = "io.modelcontextprotocol/ui";

/// The one Apps resource this server serves.
pub const BOARD_URI: &str = "ui://twilight/engine-model-board";

/// The Apps profile MIME type the board is served as.
pub const APP_MIME_TYPE: &str = "text/html;profile=mcp-app";

/// The settings object advertised for the extension.
pub fn extension_settings() -> Map<String, Value> {
    let mut settings = Map::new();
    settings.insert("mimeTypes".to_string(), json!([APP_MIME_TYPE]));
    settings
}

/// The resource-level `_meta`: CSP with no external origins,
/// no host permissions requested.
pub fn resource_ui_meta() -> MetaObject {
    let mut meta = MetaObject::new();
    meta.insert(
        "ui".to_string(),
        json!({
            "csp": {
                "connectDomains": [],
                "resourceDomains": [],
                "frameDomains": [],
                "baseUriDomains": [],
            },
            "permissions": {},
        }),
    );
    meta
}

/// The tool-level `_meta` linking a tool to its App resource.
pub fn tool_ui_meta() -> MetaObject {
    let mut meta = MetaObject::new();
    meta.insert("ui".to_string(), json!({"resourceUri": BOARD_URI}));
    meta
}

/// The board as a listable resource.
pub fn board_resource() -> Resource {
    let mut resource = Resource::new(BOARD_URI, "engine-model-board");
    resource.title = Some("Engine/model census + gate verdicts board".to_string());
    resource.description = Some(
        "Twilight's engine detection, engine health, model census, artefact \
         registry gate verdicts, and job state rendered as an MCP App. The \
         same data is available as ordinary text from the engine_detect, \
         engine_health, model_census, artefact_list, job_list, and \
         job_status tools."
            .to_string(),
    );
    resource.mime_type = Some(APP_MIME_TYPE.to_string());
    resource.meta = Some(resource_ui_meta());
    resource
}

/// Render the board HTML from a payload snapshot gathered at
/// read time by the server handler.
pub fn render_board(payload: &Value) -> String {
    embed_payload(payload)
}

/// Embed a JSON payload in the page. The payload rides in an
/// `application/json` script block; `<` is escaped so a value
/// from live state can never close the block early.
fn embed_payload(payload: &Value) -> String {
    let raw = serde_json::to_string(payload).unwrap_or_else(|_| "{}".to_string());
    let safe = raw.replace('<', "\\u003c");
    PAGE.replace("__BOARD_PAYLOAD__", &safe)
}

const PAGE: &str = r##"<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Twilight — engine/model board</title>
<style>
  body { font-family: system-ui, sans-serif; margin: 1rem; color: #1a1a1a; }
  h1 { font-size: 1.15rem; margin: 0 0 .25rem; }
  h2 { font-size: 1rem; margin: 1.1rem 0 .4rem; }
  .sub { color: #555; font-size: .85rem; margin-bottom: .75rem; }
  table { border-collapse: collapse; width: 100%; font-size: .85rem; }
  th, td { border-bottom: 1px solid #ddd; text-align: left; padding: .3rem .45rem; vertical-align: top; }
  .pass { color: #146c2e; }
  .fail { color: #b3261e; }
  .empty { color: #555; font-size: .85rem; }
</style>
</head>
<body>
<h1>Engine/model census + gate verdicts</h1>
<div class="sub" id="sub">Loading board…</div>
<h2>Engines</h2>
<table><thead><tr><th>Engine</th><th>State</th><th>Health</th></tr></thead><tbody id="engines"></tbody></table>
<h2>Models</h2>
<table><thead><tr><th>Model</th><th>Kind</th><th>State</th></tr></thead><tbody id="models"></tbody></table>
<h2>Artefacts + gate verdicts</h2>
<table><thead><tr><th>Artefact</th><th>Kind</th><th>Gate verdicts</th></tr></thead><tbody id="artefacts"></tbody></table>
<h2>Jobs</h2>
<table><thead><tr><th>Job</th><th>State</th><th>Kind</th></tr></thead><tbody id="jobs"></tbody></table>
<script type="application/json" id="board-data">__BOARD_PAYLOAD__</script>
<script>
"use strict";
function esc(s) {
  return String(s == null ? "" : s).replace(/[&<>"']/g, function (c) {
    return {"&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;"}[c];
  });
}
function rows(id, items, cells) {
  var tbody = document.getElementById(id);
  tbody.innerHTML = "";
  (items || []).forEach(function (item) {
    var tr = document.createElement("tr");
    tr.innerHTML = cells(item);
    tbody.appendChild(tr);
  });
}
function render(payload) {
  var detect = payload.engine_detect || {};
  var health = payload.engine_health || {};
  document.getElementById("sub").textContent =
    (detect.detected_count || 0) + " of " + (detect.count || 0) + " engines detected · " +
    ((payload.model_census || {}).total || 0) + " models · " +
    ((payload.artefact_list || {}).total || 0) + " artefacts · " +
    ((payload.job_list || {}).total || 0) + " jobs";
  rows("engines", detect.engines, function (e) {
    var h = health[e.name] || {};
    return "<td>" + esc(e.name) + "</td><td>" + esc(e.state) + "</td><td>" + esc(h.state || "") + "</td>";
  });
  rows("models", (payload.model_census || {}).entries, function (m) {
    return "<td>" + esc(m.name || m.path || "") + "</td><td>" + esc(m.kind || "") + "</td><td>" + esc(m.state || m.intake_state || "") + "</td>";
  });
  rows("artefacts", (payload.artefact_list || {}).artefacts, function (a) {
    var gates = (a.gate_verdicts || []).map(function (g) { return g.name + ": " + g.verdict; }).join("; ");
    return "<td>" + esc(a.id) + "</td><td>" + esc(a.kind) + "</td><td>" + esc(gates) + "</td>";
  });
  rows("jobs", (payload.job_list || {}).jobs, function (j) {
    return "<td>" + esc(j.job_id) + "</td><td>" + esc(j.state) + "</td><td>" + esc(j.kind) + "</td>";
  });
}
var initial = JSON.parse(document.getElementById("board-data").textContent);
render(initial);
// MCP Apps bridge (SEP-1865): when a host renders this page, it
// answers ui/initialize over postMessage; the app may then ask
// the host to call engine_detect and push the fresh result back
// as ui/notifications/tool-result. If no host answers, the
// embedded snapshot above stands — degradation is the default.
(function () {
  if (window.parent === window) return;
  var nextId = 1;
  var pending = {};
  window.addEventListener("message", function (ev) {
    var msg = ev.data;
    if (!msg || msg.jsonrpc !== "2.0") return;
    if (msg.id != null && pending[msg.id]) {
      var done = pending[msg.id];
      delete pending[msg.id];
      done(msg.result);
    } else if (msg.method === "ui/notifications/tool-result") {
      try {
        var text = msg.params.content[0].text;
        var fresh = JSON.parse(text);
        initial.engine_detect = fresh;
        render(initial);
      } catch (e) { /* keep the embedded snapshot */ }
    }
  });
  function send(method, params) {
    return new Promise(function (resolve) {
      var id = nextId++;
      pending[id] = resolve;
      window.parent.postMessage({jsonrpc: "2.0", id: id, method: method, params: params}, "*");
    });
  }
  send("ui/initialize", {protocolVersion: "2026-01-26", appInfo: {name: "twilight-board", version: "1"}, appCapabilities: {}})
    .then(function () { return send("tools/call", {name: "engine_detect", arguments: {}}); })
    .then(function (result) {
      try {
        var text = result.content[0].text;
        initial.engine_detect = JSON.parse(text);
        render(initial);
      } catch (e) { /* keep the embedded snapshot */ }
    })
    .catch(function () { /* embedded snapshot stands */ });
})();
</script>
</body>
</html>
"##;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn extension_settings_name_the_apps_mime_type() {
        let settings = extension_settings();
        assert_eq!(settings["mimeTypes"], json!([APP_MIME_TYPE]));
    }

    #[test]
    fn board_resource_carries_the_apps_shape() {
        let resource = board_resource();
        assert_eq!(resource.uri, BOARD_URI);
        assert_eq!(resource.mime_type.as_deref(), Some(APP_MIME_TYPE));
        let meta = resource.meta.expect("resource meta");
        let csp = &meta["ui"]["csp"];
        assert_eq!(csp["connectDomains"], json!([]));
        assert_eq!(csp["resourceDomains"], json!([]));
        assert_eq!(csp["frameDomains"], json!([]));
        assert_eq!(csp["baseUriDomains"], json!([]));
        assert_eq!(meta["ui"]["permissions"], json!({}));
    }

    #[test]
    fn payload_cannot_close_the_script_block() {
        let payload = json!({"x": "</script><script>alert(1)</script>"});
        let page = render_board(&payload);
        assert_eq!(
            page.matches("</script>").count(),
            2,
            "only the template's own closing tags: {page}"
        );
        assert!(page.contains("\\u003c/script>"), "payload `<` escaped");
    }
}
