#!/usr/bin/env python3
"""A deterministic media-QA stand-in for the control battery.

Mirrors the estate media-QA gate's calling shape: the hook appends
`--preset <preset> <media_file>` and gates on the exit code. The stub
passes any file except one whose name contains "badmedia", so the
battery can prove a FAIL verdict blocks artefact registration.
"""
import sys
from pathlib import Path


def main():
    args = sys.argv[1:]
    if len(args) != 3 or args[0] != "--preset":
        print("usage: stub_media_qa.py --preset <preset> <file>", file=sys.stderr)
        return 2
    target = Path(args[2])
    if "badmedia" in target.name:
        print(f"media-qa {target.name}: FAIL freeze-frame check (stub)")
        return 1
    print(f"media-qa {target.name}: PASS preset={args[1]} (stub)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
