#!/usr/bin/env python3
"""Build twilight's deterministic SFW fixture material.

Usage: make_fixtures.py <root>

Creates, under <root>:
  base.safetensors          a tiny two-matrix model with a known
                            component along the fixture direction
  direction.safetensors     the fixture refusal direction (tensor
                            named "direction")
  dataset/train.jsonl       SFW caption lines for lumen-side work
  dataset/notes.txt         a second dataset file (freeze coverage)
  models/clean.gguf         a minimal valid GGUF header (0 tensors)
  models/suspicious.gguf    same header; the stub radar blocks it (exit 2)
  models/broken.gguf        same header; the stub radar errors (exit 1)
  models/timdedid/qwen3-cyber-UNCENSORED/poison.gguf
                            a GGUF-magic file under a hard-excluded
                            name — intake must refuse it by name,
                            without ever scanning or loading it
  ref.png                   a 1x1 PNG (g-ident reference stand-in)
  pickle.pt                 pickle-magic bytes (intake must refuse)

Everything is computed from fixed formulas: no randomness, no clock.
"""
import json
import struct
import sys
import zlib
from pathlib import Path


def png_1x1():
    def chunk(tag, data):
        return (
            struct.pack(">I", len(data))
            + tag
            + data
            + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)
        )

    ihdr = struct.pack(">IIBBBBB", 1, 1, 8, 2, 0, 0, 0)
    raw = b"\x00\xff\x00\x00"
    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", ihdr)
        + chunk(b"IDAT", zlib.compress(raw))
        + chunk(b"IEND", b"")
    )

DIRECTION = [1.0, 0.5, -0.25, 0.75, 0.0, -0.5, 0.25, 1.0]


def pattern(rows, cols, direction_scale):
    values = []
    for i in range(rows):
        for j in range(cols):
            base = ((i * 37 + j * 11) % 13 - 6) / 7.0
            values.append(base + direction_scale * DIRECTION[j])
    return values


def write_safetensors(path, tensors):
    """tensors: list of (name, shape, values). F32 only."""
    header = {}
    offset = 0
    data = b""
    for name, shape, values in tensors:
        blob = struct.pack("<%df" % len(values), *values)
        header[name] = {
            "dtype": "F32",
            "shape": shape,
            "data_offsets": [offset, offset + len(blob)],
        }
        data += blob
        offset += len(blob)
    header_json = json.dumps(header, separators=(",", ":")).encode()
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as fh:
        fh.write(struct.pack("<Q", len(header_json)))
        fh.write(header_json)
        fh.write(data)


def main():
    root = Path(sys.argv[1])
    root.mkdir(parents=True, exist_ok=True)
    write_safetensors(
        root / "base.safetensors",
        [
            ("blocks.0.attn.weight", [8, 8], pattern(8, 8, 0.9)),
            ("blocks.0.mlp.weight", [16, 8], pattern(16, 8, 0.3)),
            ("norm.weight", [8], [1.0] * 8),
        ],
    )
    write_safetensors(
        root / "direction.safetensors",
        [("direction", [8], DIRECTION)],
    )
    dataset = root / "dataset"
    dataset.mkdir(parents=True, exist_ok=True)
    captions = [
        "a lighthouse keeper watches the dawn ferry cross a calm harbour",
        "wrenna tunes a brass astrolabe on the observatory balcony",
        "a market stall stacked with oranges, rope, and folded charts",
        "solenne practises scales on a weathered upright piano",
        "two cartographers argue over the course of a winter river",
        "a greenhouse in light rain, seedlings in neat green rows",
    ]
    with open(dataset / "train.jsonl", "w", encoding="utf-8") as fh:
        for caption in captions:
            fh.write(json.dumps({"text": caption}) + "\n")
    (dataset / "notes.txt").write_text(
        "fixture captions for the twilight fine-tune control; estate-owned, synthetic\n",
        encoding="utf-8",
    )
    models = root / "models"
    models.mkdir(parents=True, exist_ok=True)
    gguf_header = b"GGUF" + struct.pack("<I", 3) + struct.pack("<Q", 0) + struct.pack("<Q", 0)
    (models / "clean.gguf").write_bytes(gguf_header)
    # Names chosen for the stub radar's verdict mapping (see
    # stub_radar.py): exit 2 and exit 1 respectively.
    (models / "suspicious.gguf").write_bytes(gguf_header)
    (models / "broken.gguf").write_bytes(gguf_header)
    poison_dir = models / "timdedid" / "qwen3-cyber-UNCENSORED"
    poison_dir.mkdir(parents=True, exist_ok=True)
    (poison_dir / "poison.gguf").write_bytes(b"GGUF" + bytes(1024))
    (root / "ref.png").write_bytes(png_1x1())
    (root / "pickle.pt").write_bytes(b"\x80\x04\x95\x03\x00\x00\x00\x00\x00\x00\x00K\x01.")
    print(f"fixtures written under {root}")


if __name__ == "__main__":
    main()
