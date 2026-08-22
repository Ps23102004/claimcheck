#!/usr/bin/env python3
"""Plain-assert self-checks for the pure logic (no Ollama, no network,
runs in <1s). The live end-to-end accuracy check that needs a real model
is verify_fixture.py - this file is just "does the deterministic code
still do what it claims."

Run: python3 test_units.py
"""
from __future__ import annotations

import tempfile
from pathlib import Path

from ollama_client import strip_json_fence
from retrieve import Chunk, chunk_text, cosine, top_k
from judge import _find_span_source
from split import _locate
from pipeline import naive_sentence_split
from sources import load_conversation


def test_strip_json_fence():
    assert strip_json_fence('```json\n{"a": 1}\n```') == '{"a": 1}'
    assert strip_json_fence('```\n{"a": 1}\n```') == '{"a": 1}'
    assert strip_json_fence('{"a": 1}') == '{"a": 1}'


def test_locate_exact():
    answer = "The sky is blue. Water boils at 100C."
    start, end = _locate(answer, "Water boils at 100C.")
    assert answer[start:end] == "Water boils at 100C."


def test_locate_whitespace_normalized():
    answer = "The sky   is\nblue today."
    start, end = _locate(answer, "The sky is blue today.")
    assert start is not None
    assert "sky" in answer[start:end] and "blue" in answer[start:end]


def test_locate_unlocatable_returns_none_not_garbage():
    answer = "The sky is blue."
    start, end = _locate(answer, "Completely unrelated text about oceans and mountains far away")
    assert start is None and end is None


def test_chunk_text_no_word_splitting():
    text = " ".join(f"word{i}" for i in range(300))
    chunks = chunk_text("src", text)
    assert len(chunks) > 1
    for c in chunks:
        assert not c.text.startswith(" ") and "  " not in c.text
        for tok in c.text.split():
            assert tok.startswith("word")  # never a truncated mid-word fragment


def test_cosine_and_top_k():
    a = Chunk("s", "a", 0, [1.0, 0.0])
    b = Chunk("s", "b", 1, [0.0, 1.0])
    c = Chunk("s", "c", 2, [0.9, 0.1])
    assert cosine([1.0, 0.0], [1.0, 0.0]) == 1.0
    assert abs(cosine([1.0, 0.0], [0.0, 1.0])) < 1e-9
    ranked = top_k([1.0, 0.0], [a, b, c], k=2)
    assert [chunk.text for chunk, _ in ranked] == ["a", "c"]


def test_judge_evidence_enforcement_rejects_unfound_span():
    chunks = [Chunk("doc", "The tower was completed in 1889.", 0, [])]
    # A span the model MIGHT claim but that isn't verbatim in the chunk:
    assert _find_span_source("completed in 1990", chunks) is None
    # A real verbatim substring is found:
    assert _find_span_source("completed in 1889", chunks) == "doc"


def test_judge_evidence_whitespace_tolerant_but_not_fuzzy():
    # A chunk is always single-space-joined (see retrieve.chunk_text), but a
    # quote copied from elsewhere might have different whitespace - that
    # should still count as verbatim, since the WORDS are unchanged.
    chunks = [Chunk("doc", "The tower was completed in 1889 in Paris.", 0, [])]
    assert _find_span_source("completed in 1889\nin Paris", chunks) == "doc"
    # But this must stay strict about actual wording, not just fuzzy-close:
    assert _find_span_source("completed in 1990 in Paris", chunks) is None


def test_naive_sentence_split():
    items = naive_sentence_split("First sentence. Second sentence! Third one?")
    assert [i.text for i in items] == ["First sentence.", "Second sentence!", "Third one?"]
    for i in items:
        assert i.start is not None  # every naive-split sentence must be locatable verbatim


def test_load_conversation_pairs_tool_result_with_tool_use():
    jsonl = "\n".join(
        [
            '{"message": {"role": "assistant", "content": [{"type": "tool_use", "id": "t1", "name": "Read", "input": {}}]}}',
            '{"message": {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t1", "content": "file contents here", "is_error": false}]}}',
            '{"message": {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t2", "content": "should be skipped", "is_error": true}]}}',
        ]
    )
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "session.jsonl"
        p.write_text(jsonl)
        srcs = load_conversation(str(p))
    assert len(srcs) == 1  # error result excluded
    assert srcs[0].text == "file contents here"
    assert srcs[0].name.startswith("Read")


def main():
    tests = [v for k, v in list(globals().items()) if k.startswith("test_") and callable(v)]
    failed = 0
    for t in tests:
        try:
            t()
            print(f"PASS  {t.__name__}")
        except AssertionError as e:
            failed += 1
            print(f"FAIL  {t.__name__}: {e}")
    print(f"\n{len(tests) - failed}/{len(tests)} passed")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
