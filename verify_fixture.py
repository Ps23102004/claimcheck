#!/usr/bin/env python3
"""Ground-truth check: run the real pipeline (real Ollama calls, no
mocking) against fixtures/demo_answer.txt + demo_source_*.txt and compare
against known-correct verdicts. This is the actual accuracy measurement
for the report - not a unit test with a fake model.

Run: python3 verify_fixture.py
"""
from __future__ import annotations

import sys
from pathlib import Path

from pipeline import run_pipeline
from sources import load_file

FIXTURES = Path(__file__).parent / "fixtures"

# (substring that identifies the claim, expected verdict)
GROUND_TRUTH = [
    ("founded in 2016 by Elena Cho and Marcus Bell", "supported"),
    ("PickerBot 3 can pick up to 1,200 items per hour", "supported"),
    ("manufacturing plant is located in Eugene", "contradicted"),  # source says Salem
    ("plans to go public in 2025", "unsupported"),  # not addressed by either source
    ("Series B round in 2021 led by Cascade Ventures to fund international expansion", "partial"),
    ("impressive how fast Northwind scaled", "not_a_claim"),  # opinion
    ("Would Northwind consider expanding", "not_a_claim"),  # question
]


def main() -> int:
    answer = (FIXTURES / "demo_answer.txt").read_text(encoding="utf-8")
    sources = [load_file(str(p)) for p in sorted(FIXTURES.glob("demo_source_*.txt"))]

    print(f"Running pipeline on fixture: {len(answer)} chars answer, {len(sources)} sources...")
    result = run_pipeline(answer, sources)

    print(f"\ntiming: {result['timing']}")
    print(f"counts: {result['counts']}")
    print(f"\n{len(result['claims'])} claims produced by split:")
    for c in result["claims"]:
        print(f"  [{c['verdict']}] {c['text']}")

    print("\n--- ground truth check ---")
    correct = 0
    matched_ids = set()
    for substring, expected in GROUND_TRUTH:
        hit = None
        for c in result["claims"]:
            if c["id"] in matched_ids:
                continue
            if substring.lower() in c["text"].lower():
                hit = c
                break
        if hit is None:
            print(f"MISS   no split claim found containing: {substring!r}")
            continue
        matched_ids.add(hit["id"])
        ok = hit["verdict"] == expected
        correct += ok
        status = "PASS" if ok else "FAIL"
        print(f"{status}   expected={expected:<12} got={str(hit['verdict']):<12} :: {hit['text']}")
        if not ok and hit["evidence_span"]:
            print(f"         evidence shown: {hit['evidence_span']!r}")
        if not ok and hit["reasoning"]:
            print(f"         reasoning: {hit['reasoning']}")

    total = len(GROUND_TRUTH)
    print(f"\naccuracy: {correct}/{total} ({100*correct/total:.0f}%)")
    return 0 if correct == total else 1


if __name__ == "__main__":
    sys.exit(main())
