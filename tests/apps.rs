//! The MCP Apps protocol proof for twilight (SEP-1865).
//!
//! A scripted client drives the real binary over stdio through
//! two sessions against a fixture state (one censused model,
//! one registered artefact carrying a gate verdict and a
//! markup-carrying operation string, one job record):
//! - Session A declares `io.modelcontextprotocol/ui`: discover
//!   must advertise the extension back, the board must be
//!   listable and readable as a `ui://` resource with the Apps
//!   MIME type and live fixture data, and `engine_detect` must
//!   carry the `_meta.ui.resourceUri` link on its definition.
//! - Session B withholds the extension: `engine_detect` must
//!   return byte-identical text.
//!
//! Plus adversarial reads: an unknown `ui://` URI is a typed
//! refusal, a URI-less read is refused, and the markup payload
//! cannot break out of the board's embedded JSON block.

use std::io::{BufRead, BufReader, Write};
use std::process::{Child, ChildStdin, Command, Stdio};
use std::sync::mpsc::{Receiver, channel};
use std::time::Duration;

use rmcp::ServerHandler;
use serde_json::{Value, json};

use twilight::AppState;
use twilight::app;
use twilight::server::TwilightServer;

struct Client {
    child: Child,
    stdin: ChildStdin,
    lines: Receiver<String>,
    next_id: i64,
}

impl Client {
    fn spawn(config_path: &std::path::Path) -> Client {
        let mut child = Command::new(env!("CARGO_BIN_EXE_twilight"))
            .arg("--config")
            .arg(config_path)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn()
            .expect("spawn twilight");
        let stdin = child.stdin.take().expect("stdin");
        let stdout = child.stdout.take().expect("stdout");
        let (tx, rx) = channel();
        std::thread::spawn(move || {
            let reader = BufReader::new(stdout);
            for line in reader.lines() {
                match line {
                    Ok(line) => {
                        if tx.send(line).is_err() {
                            break;
                        }
                    }
                    Err(_) => break,
                }
            }
        });
        Client {
            child,
            stdin,
            lines: rx,
            next_id: 0,
        }
    }

    fn call(&mut self, method: &str, params: Value, caps: &Value) -> Value {
        self.next_id += 1;
        let id = self.next_id;
        let mut params = params;
        params["_meta"] = json!({
            "io.modelcontextprotocol/protocolVersion": "2026-07-28",
            "io.modelcontextprotocol/clientCapabilities": caps,
        });
        let request = json!({"jsonrpc": "2.0", "id": id, "method": method, "params": params});
        writeln!(self.stdin, "{request}").expect("write request");
        self.stdin.flush().expect("flush");
        loop {
            let line = self
                .lines
                .recv_timeout(Duration::from_secs(30))
                .expect("server answers within 30s");
            let value: Value = serde_json::from_str(&line).expect("response is JSON");
            if value["id"] == id {
                return value;
            }
        }
    }

    fn discover(&mut self, caps: &Value) -> Value {
        let frame = self.call("server/discover", json!({}), caps);
        assert!(frame.get("result").is_some(), "discover failed: {frame}");
        frame["result"].clone()
    }

    fn call_engine_detect_text(&mut self, caps: &Value) -> String {
        let frame = self.call(
            "tools/call",
            json!({"name": "engine_detect", "arguments": {}}),
            caps,
        );
        assert_ne!(
            frame["result"]["isError"], true,
            "engine_detect errored: {frame}"
        );
        frame["result"]["content"][0]["text"]
            .as_str()
            .expect("text content")
            .to_string()
    }
}

impl Drop for Client {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

const ARTEFACT_ID: &str = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";

fn fixture() -> (std::path::PathBuf, std::path::PathBuf) {
    let base = std::env::temp_dir().join(format!(
        "twilight-apps-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0)
    ));
    let models = base.join("models");
    std::fs::create_dir_all(&models).expect("mkdir models");
    std::fs::write(models.join("alpha.safetensors"), b"fixture").expect("write model");
    let state_dir = base.join("state");
    let artefacts = state_dir.join("artefacts");
    std::fs::create_dir_all(&artefacts).expect("mkdir artefacts");
    std::fs::write(
        artefacts.join(format!("{ARTEFACT_ID}.json")),
        json!({
            "format": "twilight-artefact/1",
            "id": ARTEFACT_ID,
            "kind": "finetuned",
            "path": "alpha.safetensors",
            "bytes": 7,
            "created_utc": "2026-12-09T00:00:00Z",
            "operation": "fixture </script><script>alert(1)</script>",
            "base": null,
            "dataset_manifest": null,
            "recipe": {},
            "gates": [{"name": "fixture-gate", "verdict": "pass", "detail": "ok"}],
            "job_id": null,
        })
        .to_string(),
    )
    .expect("write artefact");
    let jobs = state_dir.join("jobs");
    std::fs::create_dir_all(&jobs).expect("mkdir jobs");
    std::fs::write(
        jobs.join("job-fixture-1.json"),
        json!({
            "format": "twilight-job/1",
            "job_id": "job-fixture-1",
            "kind": "finetune",
            "state": "done",
            "created_utc": "2026-12-09T00:00:00Z",
            "created_unix": 0,
            "updated_utc": "2026-12-09T00:00:00Z",
            "spec": {
                "manifest_hash": "m", "base_path": "b", "base_sha256": "s",
                "adapter": "torch_script", "recipe": {}, "gates": [],
                "g_ident_reference": null, "g_ident_threshold": null,
                "media_qa_preset": null, "device": "cpu", "need_mib": 0
            },
            "gates": [{"name": "fixture-gate", "verdict": "pass", "detail": "ok"}],
            "artefact_id": null,
            "error": null,
            "log_tail": "",
        })
        .to_string(),
    )
    .expect("write job");
    let config_path = base.join("twilight.toml");
    std::fs::write(
        &config_path,
        format!(
            "state_dir = \"{}\"\nmodel_dirs = [\"{}\"]\n",
            state_dir.display(),
            models.display()
        ),
    )
    .expect("write config");
    (base, config_path)
}

fn ui_caps() -> Value {
    json!({"io.modelcontextprotocol/ui": {"mimeTypes": ["text/html;profile=mcp-app"]}})
}

#[test]
fn capabilities_advertise_the_apps_extension() {
    let (_base, config_path) = fixture();
    let state = AppState::load(Some(&config_path)).expect("load state");
    let server = TwilightServer::new(std::sync::Arc::new(state));
    let info = server.get_info();
    let caps = &info.capabilities;
    assert!(caps.tools.is_some(), "tools capability kept");
    assert!(caps.resources.is_some(), "resources capability added");
    let extensions = caps.extensions.as_ref().expect("extensions advertised");
    let ui = extensions
        .get(app::UI_EXTENSION_ID)
        .expect("Apps extension advertised");
    assert_eq!(ui["mimeTypes"], json!([app::APP_MIME_TYPE]));
}

#[test]
fn board_renders_the_fixture_state() {
    let payload = json!({
        "model_census": {"entries": [{"path": "alpha.safetensors"}], "total": 1},
    });
    let html = app::render_board(&payload);
    assert!(html.contains("Engine/model census"), "page title present");
    assert!(
        html.contains("alpha.safetensors"),
        "fixture model in payload"
    );
    assert!(!html.contains("src=\"http"), "no external resources");
}

#[test]
fn apps_session_negotiates_fetches_and_falls_back() {
    let (base, config_path) = fixture();
    let caps = ui_caps();

    // Session A — the client declares the Apps extension.
    let mut a = Client::spawn(&config_path);
    let discovered = a.discover(&caps);
    assert_eq!(
        discovered["capabilities"]["extensions"]["io.modelcontextprotocol/ui"]["mimeTypes"],
        json!(["text/html;profile=mcp-app"]),
        "discover advertises the Apps extension: {discovered}"
    );
    assert!(
        discovered["capabilities"]["resources"].is_object(),
        "resources capability advertised: {discovered}"
    );

    let frame = a.call("resources/list", json!({}), &caps);
    let resources = frame["result"]["resources"]
        .as_array()
        .expect("resources array");
    assert_eq!(resources.len(), 1, "exactly the board resource: {frame}");
    assert_eq!(resources[0]["uri"], app::BOARD_URI);
    assert_eq!(resources[0]["mimeType"], app::APP_MIME_TYPE);
    assert_eq!(
        resources[0]["_meta"]["ui"]["csp"]["connectDomains"],
        json!([]),
        "no-external-origins CSP on the listing entry"
    );
    assert_eq!(resources[0]["_meta"]["ui"]["permissions"], json!({}));

    let frame = a.call("resources/read", json!({"uri": app::BOARD_URI}), &caps);
    let contents = frame["result"]["contents"]
        .as_array()
        .unwrap_or_else(|| panic!("contents array: {frame}"));
    assert_eq!(contents.len(), 1);
    assert_eq!(contents[0]["mimeType"], app::APP_MIME_TYPE);
    let html = contents[0]["text"].as_str().expect("html text");
    assert!(
        html.contains("alpha.safetensors"),
        "live model census in board: {html}"
    );
    assert!(html.contains("fixture-gate"), "gate verdicts in board");
    assert!(html.contains("job-fixture-1"), "job state in board");
    assert!(html.contains("id=\"board-data\""), "payload block present");
    assert_eq!(
        html.matches("</script>").count(),
        2,
        "markup payload cannot close the embedded block"
    );
    assert!(
        html.contains("\\u003c/script>"),
        "payload `<` escaped in board"
    );

    let frame = a.call("tools/list", json!({}), &caps);
    let tools = frame["result"]["tools"].as_array().expect("tools array");
    let backing = tools
        .iter()
        .find(|t| t["name"] == "engine_detect")
        .expect("engine_detect served");
    assert_eq!(
        backing["_meta"]["ui"]["resourceUri"],
        app::BOARD_URI,
        "the backing tool definition links its App resource"
    );

    let text_a = a.call_engine_detect_text(&caps);
    drop(a);

    // Session B — the client withholds the extension entirely.
    let mut b = Client::spawn(&config_path);
    b.discover(&json!({}));
    let text_b = b.call_engine_detect_text(&json!({}));
    assert_eq!(
        text_a, text_b,
        "engine_detect text is byte-identical with and without the extension"
    );
    drop(b);
    let _ = std::fs::remove_dir_all(&base);
}

#[test]
fn unknown_resource_read_is_a_typed_refusal() {
    let (base, config_path) = fixture();
    let mut s = Client::spawn(&config_path);
    s.discover(&json!({}));
    let frame = s.call(
        "resources/read",
        json!({"uri": "ui://twilight/nope"}),
        &json!({}),
    );
    let error = frame.get("error").expect("error frame");
    assert_eq!(error["code"], -32602, "invalid params: {frame}");
    assert!(
        error["message"]
            .as_str()
            .unwrap_or("")
            .contains("ui://twilight/nope"),
        "message names the URI: {frame}"
    );
    drop(s);
    let _ = std::fs::remove_dir_all(&base);
}

#[test]
fn read_without_uri_is_refused() {
    let (base, config_path) = fixture();
    let mut s = Client::spawn(&config_path);
    s.discover(&json!({}));
    let frame = s.call("resources/read", json!({}), &json!({}));
    let error = frame.get("error").expect("error frame");
    assert_eq!(error["code"], -32602, "URI-less read refused: {frame}");
    assert_eq!(
        error["message"], "resources/read requires a uri",
        "pilot-pattern refusal message: {frame}"
    );
    drop(s);
    let _ = std::fs::remove_dir_all(&base);
}
