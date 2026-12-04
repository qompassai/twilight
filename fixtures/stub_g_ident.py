#!/usr/bin/env python3
"""A deterministic g-ident stage stand-in for the control battery.

The real stage is the estate's fenced internal measurement instrument
(InsightFace-class embeddings; per-production enrolment calibration,
no universal threshold). Twilight's contract with it is only: argv
ends with <reference_image> <candidate_image>, stdout carries a JSON
object with a numeric "distance". This stub honours that contract with
a fixed distance so the gate plumbing — verdict recording, threshold
judgement, registration — is verified deterministically.
"""
import json
import sys


def main():
    if len(sys.argv) != 3:
        print("usage: stub_g_ident.py <reference> <candidate>", file=sys.stderr)
        return 1
    print("FENCE: internal measurement instrument; not for distribution")
    print(json.dumps({"distance": 0.12, "model": "stub-buffalo"}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
