#!/usr/bin/env python3
"""A deterministic gguf-radar stand-in for twilight's control battery.

Mirrors the pinned radar's interface and exit-code contract:
  gguf-radar scan --no-color <file>
  exit 0 = CLEAN, 2 = SUSPICIOUS/MALICIOUS (block), 1 = ERROR (block).

The verdict is chosen by the file's name so the battery can prove
twilight maps all three exits correctly:
  name contains "suspicious" -> exit 2
  name contains "broken"     -> exit 1
  otherwise                  -> exit 0 with a CLEAN line
The real radar is exercised separately in the battery; this stub
exists so the mapping itself is verified deterministically.
"""
import sys
from pathlib import Path


def main():
    args = sys.argv[1:]
    if not args or args[0] != "scan":
        print("usage: stub-radar scan --no-color <file>", file=sys.stderr)
        return 1
    target = Path(args[-1])
    name = target.name.lower()
    if "suspicious" in name:
        print(f"{target}: VERDICT SUSPICIOUS (stub)")
        return 2
    if "broken" in name:
        print(f"{target}: ERROR cannot parse (stub)", file=sys.stderr)
        return 1
    print(f"{target}: VERDICT CLEAN (stub)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
