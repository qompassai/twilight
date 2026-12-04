//! Wire contract over real stdio: era discipline, the tool surface,
//! and the error taxonomy, exercised against the built binary.
//!
//! - a tool call before `server/discover` is refused with the typed
//!   -32022 (UNSUPPORTED_PROTOCOL_VERSION);
//! - a legacy `initialize` is refused with -32022;
//! - after discover, `tools/list` shows twelve annotated tools whose
//!   schemas all carry an explicit `properties` key;
//! - a parameter fault is a protocol error (-32602), never an isError
//!   payload; a domain refusal is the reverse.

use std::io::{BufRead, BufReader, Write};
use std::process::{Child, ChildStdin, Command, Stdio};
use std::sync::mpsc::{Receiver, channel};
use std::time::Duration;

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

    fn call(&mut self, method: &str, params: serde_json::Value) -> serde_json::Value {
        self.call_with_meta(method, params, "2026-07-28")
    }

    fn call_with_meta(
        &mut self,
        method: &str,
        mut params: serde_json::Value,
        protocol_version: &str,
    ) -> serde_json::Value {
        self.next_id += 1;
        let id = self.next_id;
        // The 2026-07-28 era carries per-request metadata in place of
        // the old initialize handshake; the framework requires it.
        params["_meta"] = serde_json::json!({
            "io.modelcontextprotocol/protocolVersion": protocol_version,
            "io.modelcontextprotocol/clientCapabilities": {},
        });
        let request = serde_json::json!({
            "jsonrpc": "2.0",
            "id": id,
            "method": method,
            "params": params,
        });
        writeln!(self.stdin, "{request}").expect("write request");
        self.stdin.flush().expect("flush");
        loop {
            let line = self
                .lines
                .recv_timeout(Duration::from_secs(15))
                .expect("server answers within 15s");
            let value: serde_json::Value = serde_json::from_str(&line).expect("response is JSON");
            if value["id"] == id {
                return value;
            }
        }
    }
}

impl Drop for Client {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

fn temp_config() -> (std::path::PathBuf, std::path::PathBuf) {
    let base = std::env::temp_dir().join(format!(
        "twilight-contract-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0)
    ));
    std::fs::create_dir_all(&base).expect("mkdir");
    let config_path = base.join("twilight.toml");
    let state_dir = base.join("state");
    std::fs::write(
        &config_path,
        format!("state_dir = \"{}\"\n", state_dir.display()),
    )
    .expect("write config");
    (base, config_path)
}

#[test]
fn era_discipline_and_tool_surface() {
    let (base, config_path) = temp_config();
    let mut client = Client::spawn(&config_path);

    // 1. A tool call before server/discover is refused with -32022.
    let early = client.call("tools/list", serde_json::json!({}));
    assert_eq!(
        early["error"]["code"], -32022,
        "pre-discover tools/list must be refused with -32022: {early}"
    );

    // 2. server/discover opens the session and names the version.
    let discovered = client.call("server/discover", serde_json::json!({}));
    let versions = discovered["result"]["supportedVersions"]
        .as_array()
        .expect("discover result carries supportedVersions");
    assert!(
        versions.iter().any(|v| v == "2026-07-28"),
        "supported versions must include 2026-07-28: {discovered}"
    );

    // 3. tools/list: twelve tools, annotated, schemas with properties.
    let listed = client.call("tools/list", serde_json::json!({}));
    let tools = listed["result"]["tools"].as_array().expect("tools array");
    assert_eq!(tools.len(), 12, "twelve tools: {listed}");
    for tool in tools {
        assert!(
            tool["annotations"]["readOnlyHint"].is_boolean(),
            "tool {} must carry annotations",
            tool["name"]
        );
        assert!(
            tool["inputSchema"]["properties"].is_object(),
            "tool {} schema must carry an explicit properties key",
            tool["name"]
        );
    }

    // 4. A read tool answers with the crate version.
    let info = client.call(
        "tools/call",
        serde_json::json!({"name": "twilight_info", "arguments": {}}),
    );
    let text = info["result"]["content"][0]["text"]
        .as_str()
        .expect("info content");
    let parsed: serde_json::Value = serde_json::from_str(text).expect("info JSON");
    assert_eq!(parsed["version"], env!("CARGO_PKG_VERSION"));

    // 5. A parameter fault is a protocol error (-32602).
    let bad = client.call(
        "tools/call",
        serde_json::json!({"name": "engine_health", "arguments": {}}),
    );
    assert_eq!(
        bad["error"]["code"], -32602,
        "missing required param must be -32602: {bad}"
    );

    // 6. A domain refusal rides an isError payload, not a protocol error.
    //    The temp dir exists but sits outside every configured dataset
    //    root (none are configured), so the freeze gate refuses it.
    let refused = client.call(
        "tools/call",
        serde_json::json!({
            "name": "dataset_manifest_create",
            "arguments": {"root": base.display().to_string(), "source_attestation": "fixture"}
        }),
    );
    assert_eq!(
        refused["result"]["isError"], true,
        "domain refusal must be an isError payload: {refused}"
    );

    // 7. A legacy initialize is refused with -32022.
    let legacy = client.call_with_meta(
        "initialize",
        serde_json::json!({
            "protocolVersion": "2025-03-26",
            "capabilities": {},
            "clientInfo": {"name": "contract-test", "version": "0"}
        }),
        "2025-03-26",
    );
    assert_eq!(
        legacy["error"]["code"], -32022,
        "legacy initialize must be refused with -32022: {legacy}"
    );

    let _ = std::fs::remove_dir_all(&base);
}
