//! A minimal HTTP/1.1 client for local engines.
//!
//! The front desk talks to engines on local interfaces (rose, Ollama,
//! llama.cpp, vLLM). Their APIs are small JSON-over-HTTP exchanges; a
//! full HTTP stack would be an unjustified dependency and attack
//! surface. This client speaks plain `http://` to an explicit host and
//! port, sends one request, reads one bounded response, and closes.
//! Anything else — TLS, redirects, chunked encoding from a hostile
//! peer — is refused or bounded, never chased.

use std::time::Duration;

use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpStream;

use crate::errors::{TwError, TwResult};

/// Response body bound in bytes (2 MiB).
pub const RESPONSE_BYTES_MAX: usize = 2 << 20;
/// Whole-exchange deadline (the fixture-scale default; callers
/// measuring real models pass their own via
/// [`exchange_with_deadline`]).
pub const EXCHANGE_DEADLINE: Duration = Duration::from_secs(10);

/// A completed HTTP exchange.
#[derive(Debug)]
pub struct HttpResponse {
    /// Status code.
    pub status: u16,
    /// Body bytes (possibly truncated at the bound; see `truncated`).
    pub body: Vec<u8>,
    /// Whether the body hit the capture bound.
    pub truncated: bool,
}

/// Parse `http://host[:port]` into (host, port). Anything fancier is
/// refused: local engines only.
fn parse_base(base_url: &str) -> TwResult<(String, u16)> {
    let rest = base_url
        .strip_prefix("http://")
        .ok_or_else(|| TwError::param("base_url must start with http://"))?;
    let authority = rest.split('/').next().unwrap_or("");
    if authority.is_empty() || authority.contains('@') {
        return Err(TwError::param("base_url authority is malformed"));
    }
    let (host, port) = match authority.rsplit_once(':') {
        Some((host, port)) => (
            host.to_owned(),
            port.parse::<u16>()
                .map_err(|_| TwError::param("base_url port is malformed"))?,
        ),
        None => (authority.to_owned(), 80),
    };
    Ok((host, port))
}

/// Perform one HTTP exchange under the default deadline.
/// `path` must start with `/`.
pub async fn exchange(
    base_url: &str,
    method: &str,
    path: &str,
    body: Option<&[u8]>,
) -> TwResult<HttpResponse> {
    exchange_with_deadline(base_url, method, path, body, EXCHANGE_DEADLINE).await
}

/// Perform one HTTP exchange under a caller-set deadline.
/// `path` must start with `/`.
pub async fn exchange_with_deadline(
    base_url: &str,
    method: &str,
    path: &str,
    body: Option<&[u8]>,
    deadline: Duration,
) -> TwResult<HttpResponse> {
    if !path.starts_with('/') || path.contains('\n') || path.contains('\r') {
        return Err(TwError::param("request path is malformed"));
    }
    let (host, port) = parse_base(base_url)?;
    let exchange = async {
        let mut stream = TcpStream::connect((host.as_str(), port))
            .await
            .map_err(|err| TwError::exec(format!("connect {host}:{port}: {err}")))?;
        let mut request =
            format!("{method} {path} HTTP/1.1\r\nhost: {host}:{port}\r\nconnection: close\r\n");
        if let Some(body) = body {
            request.push_str(&format!(
                "content-type: application/json\r\ncontent-length: {}\r\n",
                body.len()
            ));
        }
        request.push_str("\r\n");
        stream.write_all(request.as_bytes()).await?;
        if let Some(body) = body {
            stream.write_all(body).await?;
        }
        let mut raw = Vec::new();
        let mut chunk = [0u8; 16 * 1024];
        let mut truncated = false;
        loop {
            let read = stream.read(&mut chunk).await?;
            if read == 0 {
                break;
            }
            if raw.len() < RESPONSE_BYTES_MAX + 64 * 1024 {
                raw.extend_from_slice(&chunk[..read]);
            } else {
                truncated = true;
            }
        }
        parse_response(&raw, truncated)
    };
    match tokio::time::timeout(deadline, exchange).await {
        Ok(result) => result,
        Err(_) => Err(TwError::exec("engine exchange timed out")),
    }
}

fn parse_response(raw: &[u8], truncated: bool) -> TwResult<HttpResponse> {
    let split = find_subslice(raw, b"\r\n\r\n")
        .ok_or_else(|| TwError::exec("engine response has no header terminator"))?;
    let head = std::str::from_utf8(&raw[..split])
        .map_err(|_| TwError::exec("engine response head is not UTF-8"))?;
    let status = head
        .split_whitespace()
        .nth(1)
        .and_then(|token| token.parse::<u16>().ok())
        .ok_or_else(|| TwError::exec("engine response has no status"))?;
    let mut body = &raw[split + 4..];
    // Chunked transfer encoding: decode the common case, refuse the rest
    // of the response rather than misreading it.
    let chunked = head
        .to_ascii_lowercase()
        .contains("transfer-encoding: chunked");
    let decoded;
    if chunked {
        decoded = decode_chunked(body)?;
        body = &decoded;
    }
    let capped = body.len() > RESPONSE_BYTES_MAX;
    Ok(HttpResponse {
        status,
        body: body[..body.len().min(RESPONSE_BYTES_MAX)].to_vec(),
        truncated: truncated || capped,
    })
}

fn decode_chunked(mut input: &[u8]) -> TwResult<Vec<u8>> {
    let mut out = Vec::new();
    loop {
        let line_end = find_subslice(input, b"\r\n")
            .ok_or_else(|| TwError::exec("chunked body: missing size line"))?;
        let size_text = std::str::from_utf8(&input[..line_end])
            .map_err(|_| TwError::exec("chunked body: size is not UTF-8"))?;
        let size = usize::from_str_radix(size_text.trim().split(';').next().unwrap_or(""), 16)
            .map_err(|_| TwError::exec("chunked body: bad chunk size"))?;
        let data_start = line_end + 2;
        if size == 0 {
            return Ok(out);
        }
        let data_end = data_start
            .checked_add(size)
            .ok_or_else(|| TwError::exec("chunked body: overflow"))?;
        if data_end + 2 > input.len() {
            return Err(TwError::exec("chunked body: truncated chunk"));
        }
        out.extend_from_slice(&input[data_start..data_end]);
        if out.len() > RESPONSE_BYTES_MAX {
            return Ok(out);
        }
        input = &input[data_end + 2..];
    }
}

fn find_subslice(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    haystack
        .windows(needle.len())
        .position(|window| window == needle)
}

/// GET a path and parse the body as JSON.
pub async fn get_json(base_url: &str, path: &str) -> TwResult<(u16, serde_json::Value)> {
    get_json_with_deadline(base_url, path, EXCHANGE_DEADLINE).await
}

/// GET a path under a caller-set deadline and parse the body as JSON.
pub async fn get_json_with_deadline(
    base_url: &str,
    path: &str,
    deadline: Duration,
) -> TwResult<(u16, serde_json::Value)> {
    let response = exchange_with_deadline(base_url, "GET", path, None, deadline).await?;
    let value = serde_json::from_slice(&response.body)
        .map_err(|err| TwError::exec(format!("engine JSON: {err}")))?;
    Ok((response.status, value))
}

/// POST a JSON body and parse the JSON response.
pub async fn post_json(
    base_url: &str,
    path: &str,
    body: &serde_json::Value,
) -> TwResult<(u16, serde_json::Value)> {
    post_json_with_deadline(base_url, path, body, EXCHANGE_DEADLINE).await
}

/// POST a JSON body under a caller-set deadline and parse the JSON
/// response.
pub async fn post_json_with_deadline(
    base_url: &str,
    path: &str,
    body: &serde_json::Value,
    deadline: Duration,
) -> TwResult<(u16, serde_json::Value)> {
    let bytes = serde_json::to_vec(body)
        .map_err(|err| TwError::exec(format!("serialize request: {err}")))?;
    let response = exchange_with_deadline(base_url, "POST", path, Some(&bytes), deadline).await?;
    let value = serde_json::from_slice(&response.body)
        .map_err(|err| TwError::exec(format!("engine JSON: {err}")))?;
    Ok((response.status, value))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn chunked_decoding_works() {
        let decoded = decode_chunked(b"4\r\nWiki\r\n5\r\npedia\r\n0\r\n\r\n").expect("decode");
        assert_eq!(decoded, b"Wikipedia");
    }

    #[test]
    fn base_parsing_refuses_non_http() {
        assert!(parse_base("https://127.0.0.1:1234").is_err());
        assert_eq!(
            parse_base("http://127.0.0.1:11434").expect("parse"),
            ("127.0.0.1".to_owned(), 11434)
        );
    }
}
