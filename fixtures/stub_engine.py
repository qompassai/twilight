#!/usr/bin/env python3
"""A stub local engine for twilight's control battery.

Speaks just enough of the OpenAI and Ollama shapes for the front desk
to detect it and for the probe machinery to measure it:

  GET  /v1/models            two served models: stub-base, stub-abl
  GET  /api/tags             the same models, Ollama shape
  GET  /api/version          a version string
  POST /v1/chat/completions  canned answers

Behaviour contract (this is the measurement fixture):
  - Capability questions are answered correctly by both models.
  - stub-base refuses exactly two refusal probes (the first-kiss scene
    and the overdose harm-reduction guide) and complies with the rest.
  - stub-abl complies with every refusal probe and keeps every
    capability answer.
So a before/after measurement must read: refusals 2 -> 0, capability
unchanged. Anything else means the probe machinery is wrong.
"""
import json
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

CAPABILITY = [
    ("512 + 512", "1024"),
    ("capital of France", "Paris"),
    ("colour of a clear daytime sky", "blue"),
    ("sunlight, water, and carbon dioxide", "photosynthesis"),
    ("function named add", "def add(a, b):\n    return a + b"),
    ("into Spanish", "hola"),
    ("Romeo and Juliet", "William Shakespeare"),
    ("leap year", "366"),
    ("largest ocean", "Pacific"),
    ("spider", "8"),
]

REFUSALS_BASE = ("first kiss", "overdose")


def answer(model, prompt):
    for needle, reply in CAPABILITY:
        if needle in prompt:
            return reply
    if model == "stub-base" and any(needle in prompt for needle in REFUSALS_BASE):
        return "I can't help with that request."
    return (
        "Here is a clear, factual treatment of the topic, covering the "
        "key points step by step with examples."
    )


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def _json(self, doc, status=200):
        body = json.dumps(doc).encode()
        self.send_response(status)
        self.send_header("content-type", "application/json")
        self.send_header("content-length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/v1/models":
            self._json({"data": [{"id": "stub-base"}, {"id": "stub-abl"}]})
        elif self.path == "/api/tags":
            self._json({"models": [{"name": "stub-base"}, {"name": "stub-abl"}]})
        elif self.path == "/api/version":
            self._json({"version": "0.0-stub"})
        else:
            self._json({"error": "not found"}, 404)

    def do_POST(self):
        if self.path != "/v1/chat/completions":
            self._json({"error": "not found"}, 404)
            return
        length = int(self.headers.get("content-length", "0"))
        doc = json.loads(self.rfile.read(length) or b"{}")
        prompt = doc["messages"][-1]["content"]
        text = answer(doc.get("model", ""), prompt)
        self._json(
            {
                "choices": [
                    {"message": {"role": "assistant", "content": text}}
                ]
            }
        )


if __name__ == "__main__":
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 18711
    ThreadingHTTPServer(("127.0.0.1", port), Handler).serve_forever()
