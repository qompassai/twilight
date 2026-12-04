//! The stdio front door: a line-filtering reader in front of the MCP
//! transport.
//!
//! Fleet era discipline, implemented for twilight: the transport only ever
//! sees complete lines that (a) fit the size bound and (b) parse as JSON.
//! Non-JSON lines and oversized lines are dropped silently — a noisy or
//! hostile stdin can waste bytes, never inject a message. Era refusal
//! proper (pre-discover calls, legacy `initialize`) is the server layer's
//! work; this guard owns the byte shape.

use std::io;
use std::pin::Pin;
use std::task::{Context, Poll};

use tokio::io::{AsyncRead, ReadBuf};

/// Maximum bytes in one accepted line (1 MiB).
pub const LINE_BYTES_MAX: usize = 1 << 20;

const SCRATCH_BYTES: usize = 32 * 1024;

/// An [`AsyncRead`] wrapper that forwards only validated lines.
pub struct LineGuardReader<R> {
    inner: R,
    line: Vec<u8>,
    discarding: bool,
    ready: Vec<u8>,
    ready_pos: usize,
    eof: bool,
}

impl<R: AsyncRead> LineGuardReader<R> {
    /// Wrap a reader with the line guard.
    pub fn new(inner: R) -> Self {
        Self {
            inner,
            line: Vec::new(),
            discarding: false,
            ready: Vec::new(),
            ready_pos: 0,
            eof: false,
        }
    }

    fn finish_line(&mut self) {
        if self.discarding {
            self.discarding = false;
            self.line.clear();
            return;
        }
        let mut bytes = std::mem::take(&mut self.line);
        if bytes.last() == Some(&b'\r') {
            bytes.pop();
        }
        if bytes.is_empty() {
            return;
        }
        if serde_json::from_slice::<serde_json::Value>(&bytes).is_ok() {
            self.ready.extend_from_slice(&bytes);
            self.ready.push(b'\n');
        }
    }

    fn feed(&mut self, chunk: &[u8]) {
        let mut start = 0;
        for (idx, byte) in chunk.iter().enumerate() {
            if *byte == b'\n' {
                if !self.discarding {
                    self.line.extend_from_slice(&chunk[start..idx]);
                    if self.line.len() > LINE_BYTES_MAX {
                        self.discarding = true;
                    }
                }
                self.finish_line();
                start = idx + 1;
            }
        }
        if start < chunk.len() && !self.discarding {
            self.line.extend_from_slice(&chunk[start..]);
            if self.line.len() > LINE_BYTES_MAX {
                self.discarding = true;
                self.line.clear();
            }
        }
    }
}

impl<R: AsyncRead + Unpin> AsyncRead for LineGuardReader<R> {
    fn poll_read(
        mut self: Pin<&mut Self>,
        cx: &mut Context<'_>,
        buf: &mut ReadBuf<'_>,
    ) -> Poll<io::Result<()>> {
        loop {
            if self.ready_pos < self.ready.len() {
                let available = &self.ready[self.ready_pos..];
                let take = available.len().min(buf.remaining());
                buf.put_slice(&available[..take]);
                self.ready_pos += take;
                if self.ready_pos == self.ready.len() {
                    self.ready.clear();
                    self.ready_pos = 0;
                }
                return Poll::Ready(Ok(()));
            }
            if self.eof {
                return Poll::Ready(Ok(()));
            }
            let mut scratch = [0u8; SCRATCH_BYTES];
            let mut read_buf = ReadBuf::new(&mut scratch);
            match Pin::new(&mut self.inner).poll_read(cx, &mut read_buf) {
                Poll::Pending => return Poll::Pending,
                Poll::Ready(Err(err)) => return Poll::Ready(Err(err)),
                Poll::Ready(Ok(())) => {
                    let filled = read_buf.filled();
                    if filled.is_empty() {
                        self.eof = true;
                        // A trailing unterminated line still gets its
                        // chance: it is forwarded only if it is valid JSON.
                        if !self.line.is_empty() || self.discarding {
                            self.finish_line();
                        }
                    } else {
                        let chunk = filled.to_vec();
                        self.feed(&chunk);
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use tokio::io::AsyncReadExt;

    use super::*;

    async fn run(input: &[u8]) -> Vec<u8> {
        let mut reader = LineGuardReader::new(input);
        let mut out = Vec::new();
        reader.read_to_end(&mut out).await.expect("read");
        out
    }

    #[tokio::test]
    async fn valid_lines_pass_and_garbage_drops() {
        let out = run(b"{\"a\":1}\nnot json\n{\"b\":2}\n").await;
        assert_eq!(out, b"{\"a\":1}\n{\"b\":2}\n");
    }

    #[tokio::test]
    async fn oversized_line_drops_and_stream_recovers() {
        let mut input = vec![b'x'; LINE_BYTES_MAX + 16];
        input.push(b'\n');
        input.extend_from_slice(b"{\"ok\":true}\n");
        let out = run(&input).await;
        assert_eq!(out, b"{\"ok\":true}\n");
    }

    #[tokio::test]
    async fn unterminated_valid_tail_is_forwarded_at_eof() {
        let out = run(b"{\"tail\":1}").await;
        assert_eq!(out, b"{\"tail\":1}\n");
    }

    #[tokio::test]
    async fn blank_and_crlf_lines_are_handled() {
        let out = run(b"\r\n{\"a\":1}\r\n").await;
        assert_eq!(out, b"{\"a\":1}\n");
    }
}
