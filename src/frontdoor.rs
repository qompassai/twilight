//! The era guard front door: twilight speaks the MCP modern era
//! only (2026-07-28). The guard owns the stdio front door; the
//! rmcp service sits behind an in-process duplex and never sees a
//! legacy handshake. The byte shape of the inbound stream is the
//! line guard's work (see `guard`); this component owns frame
//! classification.
//!
//! - `server/discover` and every modern-era request/notification
//!   is forwarded to the service untouched.
//! - `initialize` (any version) is answered here with the typed
//!   `-32022` unsupported-version error naming the supported era,
//!   and is never forwarded: there is no legacy session to open.
//! - `ping` carrying the modern era's `_meta` fields is answered
//!   here with an empty result `{}` (fleet ping cure, 2026-12-09):
//!   ping is a stateless liveness check and the SDK has no ping
//!   handler (a forwarded modern ping draws `-32601` once the
//!   service has served a request). Any other `ping` forwards
//!   untouched, so the SDK's era refusals (`-32022` legacy,
//!   `-32602` missing/malformed) are preserved exactly.
//! - `resources/read` is shape-checked here (the gunsmith pilot's
//!   guard pattern): a read whose params carry no non-empty string
//!   `uri` is answered with `-32602` "resources/read requires a
//!   uri" instead of dying inside the SDK's typed parser, which
//!   reports it as `-32601`. Well-formed reads forward untouched;
//!   unknown URIs remain the service's own `-32602` refusal.
//! - Malformed lines are forwarded; the service's own parser is
//!   the authority on protocol errors (the guard does not invent
//!   a second error dialect). In the stdio serve path the line
//!   guard has already dropped non-JSON lines before they reach
//!   this component.
//!
//! Known simplification, recorded with the cure: like bacchetta's
//! guard, this one carries no cross-stream ordering barrier —
//! refusals and service responses share the stdout mutex but are
//! not sequenced against each other. A legacy client sends
//! `initialize` before anything else, so the interleave is not
//! reachable in the refusal path's real use.

use std::sync::Arc;

use serde_json::{Value, json};
use tokio::io::{AsyncBufReadExt, AsyncRead, AsyncWriteExt, BufReader};
use tokio::sync::Mutex;

/// The MCP unsupported-protocol-version error code.
const UNSUPPORTED_PROTOCOL_VERSION: i64 = -32022;

/// The JSON-RPC invalid-params error code.
const INVALID_PARAMS: i64 = -32602;

/// The one era this server speaks.
pub const SUPPORTED_ERA: &str = "2026-07-28";

/// Bound on one inbound line (4 MiB, the fleet's line bound; the
/// line guard's own bound is tighter, this is the front door's
/// defensive bound).
const MAX_LINE_BYTES: usize = 4 * 1024 * 1024;

/// Duplex buffer between the front door and the SDK service.
pub const DUPLEX_BUFFER_BYTES: usize = 1024 * 1024;

pub type SharedStdout = Arc<Mutex<tokio::io::Stdout>>;

enum Classified {
    /// Forward the line to the service.
    Forward,
    /// A legacy `initialize` request: refuse it here, with this id.
    RefuseInitialize(Value),
    /// A notification-shaped `initialize` (no id): it opens
    /// nothing and is answered with nothing; drop it.
    Drop,
    /// A modern-era `ping` request: answer it here with an empty
    /// result, carrying this id. The SDK never sees it.
    AnswerPing(Value),
    /// A `resources/read` request whose params carry no usable
    /// `uri`: refuse it here with `-32602`, carrying this id.
    RefuseRead(Value),
}

fn classify(line: &[u8]) -> Classified {
    let Ok(value) = serde_json::from_slice::<Value>(line) else {
        return Classified::Forward;
    };
    if value.get("method").and_then(Value::as_str) == Some("ping") {
        return match value.get("id") {
            Some(id) if !id.is_null() && ping_is_modern(&value) => {
                Classified::AnswerPing(id.clone())
            }
            _ => Classified::Forward,
        };
    }
    if value.get("method").and_then(Value::as_str) == Some("resources/read") {
        if read_has_uri(&value) {
            return Classified::Forward;
        }
        return match value.get("id") {
            Some(id) if !id.is_null() => Classified::RefuseRead(id.clone()),
            _ => Classified::Drop,
        };
    }
    if value.get("method").and_then(Value::as_str) != Some("initialize") {
        return Classified::Forward;
    }
    match value.get("id") {
        Some(id) if !id.is_null() => Classified::RefuseInitialize(id.clone()),
        _ => Classified::Drop,
    }
}

/// Whether a frame's `params._meta` carries the modern era's
/// required fields, as the SDK validates them on every forwarded
/// request: `io.modelcontextprotocol/protocolVersion` naming the
/// modern version, and `io.modelcontextprotocol/clientCapabilities`
/// present as an object. (The bunker cure's check, ported verbatim
/// in shape: primo mirror bunker @ 4f65926.)
fn ping_is_modern(value: &Value) -> bool {
    let Some(meta) = value
        .get("params")
        .and_then(|p| p.get("_meta"))
        .and_then(Value::as_object)
    else {
        return false;
    };
    let version_ok = meta
        .get("io.modelcontextprotocol/protocolVersion")
        .and_then(Value::as_str)
        == Some(SUPPORTED_ERA);
    let caps_ok = meta
        .get("io.modelcontextprotocol/clientCapabilities")
        .is_some_and(Value::is_object);
    version_ok && caps_ok
}

/// Whether a `resources/read` frame's params carry a non-empty
/// string `uri` (the gunsmith pilot's `validate_read` shape).
fn read_has_uri(value: &Value) -> bool {
    value
        .get("params")
        .and_then(Value::as_object)
        .and_then(|params| params.get("uri"))
        .and_then(Value::as_str)
        .is_some_and(|uri| !uri.is_empty())
}

fn read_refusal_frame(id: &Value) -> String {
    json!({
        "jsonrpc": "2.0",
        "id": id,
        "error": {
            "code": INVALID_PARAMS,
            "message": "resources/read requires a uri",
        },
    })
    .to_string()
}

fn refusal_frame(id: &Value) -> String {
    json!({
        "jsonrpc": "2.0",
        "id": id,
        "error": {
            "code": UNSUPPORTED_PROTOCOL_VERSION,
            "message": format!(
                "unsupported protocol version: twilight speaks MCP {SUPPORTED_ERA} only; open with server/discover"
            ),
            "data": {"supported": [SUPPORTED_ERA]},
        },
    })
    .to_string()
}

fn ping_frame(id: &Value) -> String {
    json!({"jsonrpc": "2.0", "id": id, "result": {}}).to_string()
}

/// Read the inbound stream line by line, refusing legacy
/// handshakes, answering modern pings, and forwarding everything
/// else to the service's side of the duplex. Ends at stdin EOF;
/// shutting the duplex write side down is what ends the service
/// (a mere drop does not signal EOF while the pump still holds
/// the read half).
pub async fn run<R: AsyncRead + Unpin>(
    stdin: R,
    mut client_write: tokio::io::WriteHalf<tokio::io::DuplexStream>,
    stdout: SharedStdout,
) -> std::io::Result<()> {
    let mut reader = BufReader::new(stdin);
    let mut line: Vec<u8> = Vec::new();
    loop {
        line.clear();
        let n = reader.read_until(b'\n', &mut line).await?;
        if n == 0 {
            break;
        }
        if line.len() > MAX_LINE_BYTES {
            // Over-bound input is not forwarded; the session ends
            // rather than buffering without limit.
            break;
        }
        match classify(&line) {
            Classified::Forward => {
                client_write.write_all(&line).await?;
                if !line.ends_with(b"\n") {
                    client_write.write_all(b"\n").await?;
                }
                client_write.flush().await?;
            }
            Classified::RefuseInitialize(id) => {
                let frame = refusal_frame(&id);
                let mut out = stdout.lock().await;
                out.write_all(frame.as_bytes()).await?;
                out.write_all(b"\n").await?;
                out.flush().await?;
            }
            Classified::RefuseRead(id) => {
                let frame = read_refusal_frame(&id);
                let mut out = stdout.lock().await;
                out.write_all(frame.as_bytes()).await?;
                out.write_all(b"\n").await?;
                out.flush().await?;
            }
            Classified::Drop => {}
            Classified::AnswerPing(id) => {
                let frame = ping_frame(&id);
                let mut out = stdout.lock().await;
                out.write_all(frame.as_bytes()).await?;
                out.write_all(b"\n").await?;
                out.flush().await?;
            }
        }
    }
    // Signal EOF to the service's read side so it can end; the
    // pump keeps the read half alive to drain final responses.
    let _ = client_write.shutdown().await;
    Ok(())
}

/// Copy service responses from the duplex back to stdout.
pub async fn pump(
    client_read: tokio::io::ReadHalf<tokio::io::DuplexStream>,
    stdout: SharedStdout,
) -> std::io::Result<()> {
    let mut reader = BufReader::new(client_read);
    let mut line: Vec<u8> = Vec::new();
    loop {
        line.clear();
        let n = reader.read_until(b'\n', &mut line).await?;
        if n == 0 {
            break;
        }
        let mut out = stdout.lock().await;
        out.write_all(&line).await?;
        if !line.ends_with(b"\n") {
            out.write_all(b"\n").await?;
        }
        out.flush().await?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn classify_str(s: &str) -> Classified {
        classify(s.as_bytes())
    }

    #[test]
    fn modern_requests_forward() {
        assert!(matches!(
            classify_str(
                "{\"jsonrpc\":\"2.0\",\"id\":1,\"method\":\"server/discover\",\"params\":{}}"
            ),
            Classified::Forward
        ));
        assert!(matches!(
            classify_str("{\"jsonrpc\":\"2.0\",\"id\":2,\"method\":\"tools/list\",\"params\":{}}"),
            Classified::Forward
        ));
        assert!(matches!(
            classify_str("not json at all"),
            Classified::Forward
        ));
    }

    #[test]
    fn initialize_with_an_id_is_refused() {
        let frame = "{\"id\":7,\"jsonrpc\":\"2.0\",\"method\":\"initialize\",\"params\":{\"protocolVersion\":\"2024-11-05\"}}";
        match classify_str(frame) {
            Classified::RefuseInitialize(id) => assert_eq!(id, json!(7)),
            _ => panic!("initialize must be refused"),
        }
        let refusal = refusal_frame(&json!(7));
        let parsed: Value = serde_json::from_str(&refusal).expect("refusal is JSON");
        assert_eq!(parsed["error"]["code"], UNSUPPORTED_PROTOCOL_VERSION);
        assert_eq!(parsed["error"]["data"]["supported"][0], SUPPORTED_ERA);
    }

    #[test]
    fn notification_shaped_initialize_is_dropped_not_answered() {
        assert!(matches!(
            classify_str("{\"jsonrpc\":\"2.0\",\"method\":\"initialize\",\"params\":{}}"),
            Classified::Drop
        ));
    }
    #[test]
    fn modern_ping_is_answered_at_the_guard() {
        let frame = "{\"jsonrpc\":\"2.0\",\"id\":4,\"method\":\"ping\",\"params\":{\"_meta\":{\"io.modelcontextprotocol/protocolVersion\":\"2026-07-28\",\"io.modelcontextprotocol/clientCapabilities\":{}}}}";
        match classify_str(frame) {
            Classified::AnswerPing(id) => assert_eq!(id, json!(4)),
            _ => panic!("modern ping must be answered at the guard"),
        }
        let frame_out = ping_frame(&json!(4));
        let parsed: Value = serde_json::from_str(&frame_out).expect("ping frame is JSON");
        assert_eq!(parsed["result"], json!({}));
        assert!(parsed.get("error").is_none());
    }

    #[test]
    fn non_modern_ping_forwards_to_the_sdks_era_refusals() {
        // Legacy-era _meta, missing _meta, empty params, and a
        // modern version without clientCapabilities all forward
        // untouched, so the SDK's era refusals (-32022 legacy,
        // -32602 missing/malformed) are preserved exactly. A
        // notification-shaped ping (no id) also forwards, as today.
        for frame in [
            "{\"jsonrpc\":\"2.0\",\"id\":1,\"method\":\"ping\",\"params\":{\"_meta\":{\"io.modelcontextprotocol/protocolVersion\":\"2025-06-18\",\"io.modelcontextprotocol/clientCapabilities\":{}}}}",
            "{\"jsonrpc\":\"2.0\",\"id\":2,\"method\":\"ping\"}",
            "{\"jsonrpc\":\"2.0\",\"id\":3,\"method\":\"ping\",\"params\":{}}",
            "{\"jsonrpc\":\"2.0\",\"id\":4,\"method\":\"ping\",\"params\":{\"_meta\":{\"io.modelcontextprotocol/protocolVersion\":\"2026-07-28\"}}}",
            "{\"jsonrpc\":\"2.0\",\"method\":\"ping\",\"params\":{\"_meta\":{\"io.modelcontextprotocol/protocolVersion\":\"2026-07-28\",\"io.modelcontextprotocol/clientCapabilities\":{}}}}",
        ] {
            assert!(
                matches!(classify_str(frame), Classified::Forward),
                "expected forward for {frame}"
            );
        }
    }

    #[test]
    fn uri_less_read_is_refused_at_the_guard() {
        for frame in [
            "{\"jsonrpc\":\"2.0\",\"id\":2,\"method\":\"resources/read\"}",
            "{\"jsonrpc\":\"2.0\",\"id\":2,\"method\":\"resources/read\",\"params\":{}}",
            "{\"jsonrpc\":\"2.0\",\"id\":2,\"method\":\"resources/read\",\"params\":{\"uri\":3}}",
            "{\"jsonrpc\":\"2.0\",\"id\":2,\"method\":\"resources/read\",\"params\":{\"uri\":\"\"}}",
        ] {
            match classify_str(frame) {
                Classified::RefuseRead(id) => assert_eq!(id, json!(2)),
                _ => panic!("expected RefuseRead for {frame}"),
            }
        }
        let refusal = read_refusal_frame(&json!(2));
        let parsed: Value = serde_json::from_str(&refusal).expect("refusal is JSON");
        assert_eq!(parsed["error"]["code"], INVALID_PARAMS);
        assert_eq!(parsed["error"]["message"], "resources/read requires a uri");
    }

    #[test]
    fn well_formed_read_forwards_and_notification_shaped_bad_read_drops() {
        assert!(matches!(
            classify_str(
                "{\"jsonrpc\":\"2.0\",\"id\":1,\"method\":\"resources/read\",\"params\":{\"uri\":\"ui://twilight/engine-model-board\"}}"
            ),
            Classified::Forward
        ));
        assert!(matches!(
            classify_str("{\"jsonrpc\":\"2.0\",\"method\":\"resources/read\",\"params\":{}}"),
            Classified::Drop
        ));
    }
}
