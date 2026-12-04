#!/usr/bin/env python3
"""Twilight's fixture trainer: a real (tiny) training computation that
stands in for a production trainer behind both adapter shapes.

  torch_script shape:  fixture_trainer.py <job_spec.json>
      reads base_path + dataset_root from the spec, writes the trained
      artefact into the spec's output_dir and a receipt.json naming it
      in the working directory.
  ai_toolkit shape:    fixture_trainer.py <job_config.json>
      reads base_model_path + output_path from the generated config
      and writes the trained artefact at output_path.

The computation is honest and deterministic: gradient descent fits a
single scalar to the dataset's line lengths (MSE loss, recorded before
and after), and the fitted scalar shifts the base model's first matrix.
It is a fixture, not a production trainer — the control it serves
proves twilight's job discipline (manifest, idle gate, gates,
registry), not training quality.
"""
import json
import struct
import sys
from pathlib import Path


def read_safetensors(path):
    raw = Path(path).read_bytes()
    (header_len,) = struct.unpack("<Q", raw[:8])
    header = json.loads(raw[8 : 8 + header_len])
    data = raw[8 + header_len :]
    tensors = {}
    for name, meta in header.items():
        if name == "__metadata__":
            continue
        begin, end = meta["data_offsets"]
        count = end - begin
        assert meta["dtype"] == "F32"
        tensors[name] = (meta["shape"], list(struct.unpack("<%df" % (count // 4), data[begin:end])))
    return header, tensors


def write_safetensors(path, header, tensors):
    order = sorted(tensors, key=lambda n: header[n]["data_offsets"][0])
    data = b""
    new_header = {}
    offset = 0
    for name in order:
        shape, values = tensors[name]
        blob = struct.pack("<%df" % len(values), *values)
        new_header[name] = {
            "dtype": "F32",
            "shape": shape,
            "data_offsets": [offset, offset + len(blob)],
        }
        data += blob
        offset += len(blob)
    header_json = json.dumps(new_header, separators=(",", ":")).encode()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as fh:
        fh.write(struct.pack("<Q", len(header_json)))
        fh.write(header_json)
        fh.write(data)


def train(base_path, dataset_root):
    lines = [
        json.loads(line)["text"]
        for line in (Path(dataset_root) / "train.jsonl").read_text().splitlines()
        if line.strip()
    ]
    targets = [float(len(line)) for line in lines]
    w = 0.0
    lr = 0.005

    def loss(value):
        return sum((value - t) ** 2 for t in targets) / len(targets)

    loss_first = loss(w)
    for _ in range(60):
        grad = 2.0 * sum(w - t for t in targets) / len(targets)
        w -= lr * grad
    loss_last = loss(w)
    header, tensors = read_safetensors(base_path)
    first = sorted(tensors, key=lambda n: header[n]["data_offsets"][0])[0]
    shape, values = tensors[first]
    delta = w * 1e-4
    tensors[first] = (shape, [v + delta for v in values])
    metrics = {
        "lines": len(lines),
        "loss_first": round(loss_first, 4),
        "loss_last": round(loss_last, 4),
        "delta_applied": delta,
        "tensor_shifted": first,
    }
    return header, tensors, metrics


def emit_image(doc, kind):
    """Write a 1x1 PNG artefact + receipt (torch_script shape only)."""
    import zlib

    def chunk(tag, data):
        return (
            struct.pack(">I", len(data))
            + tag
            + data
            + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)
        )

    ihdr = struct.pack(">IIBBBBB", 1, 1, 8, 2, 0, 0, 0)
    png = (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", ihdr)
        + chunk(b"IDAT", zlib.compress(b"\x00\x00\xff\x00"))
        + chunk(b"IEND", b"")
    )
    name = "badmedia.png" if kind == "badmedia" else "frame.png"
    out = Path(doc["output_dir"]) / name
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(png)
    receipt = {"artefact_path": str(out), "metrics": {"emitted": kind}}
    Path("receipt.json").write_text(json.dumps(receipt, indent=2))
    print(f"fixture trainer (torch_script): emitted {name}")


def main():
    doc = json.loads(Path(sys.argv[1]).read_text())
    if "base_path" in doc:  # torch_script job spec
        emit = doc.get("recipe", {}).get("emit")
        if emit in ("image", "badmedia"):
            emit_image(doc, emit)
            return 0
        header, tensors, metrics = train(doc["base_path"], doc["dataset_root"])
        out = Path(doc["output_dir"]) / "finetuned.safetensors"
        write_safetensors(out, header, tensors)
        receipt = {"artefact_path": str(out), "metrics": metrics}
        Path("receipt.json").write_text(json.dumps(receipt, indent=2))
        print(f"fixture trainer (torch_script): loss {metrics['loss_first']} -> {metrics['loss_last']}")
    elif "base_model_path" in doc:  # ai_toolkit generated config
        header, tensors, metrics = train(doc["base_model_path"], doc["dataset_root"])
        write_safetensors(doc["output_path"], header, tensors)
        print(f"fixture trainer (ai_toolkit): loss {metrics['loss_first']} -> {metrics['loss_last']}")
    else:
        print("unrecognised trainer input", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
