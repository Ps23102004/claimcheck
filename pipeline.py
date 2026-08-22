"""Orchestrates split -> retrieve -> judge. Shared by cli.py and server.py
so the two entry points can't drift out of sync.

Model-swap discipline (OLLAMA_MAX_LOADED_MODELS=1, so every swap between
the chat model and the embed model evicts the other one):

    1. split_claims()      - chat model loads once
    2. embed everything    - embed model loads once (all source chunks +
                              all claim texts, in one uninterrupted batch)
    3. judge every claim   - chat model loads once more

That's the minimum possible: 2 swaps total. Split must run before we know
what to embed, and judge must run after retrieval, so this is as good as
it gets without merging steps.
"""
from __future__ import annotations

import re
import time
from collections import Counter

from ollama_client import CHAT_MODEL, embed
from retrieve import chunk_text, embed_all, top_k
from sources import Source
from split import SplitItem, split_claims
from split import _locate as locate_span
from judge import Verdict, judge_claim

_SENTENCE_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'])")


def naive_sentence_split(answer: str) -> list[SplitItem]:
    """Regex sentence splitter for --no-llm mode: no model call at all,
    so this is intentionally dumb (fixed punctuation boundaries, no
    claim/not-a-claim judgment). Good enough for 'show me what retrieval
    finds' without touching the LLM."""
    items = []
    for sent in _SENTENCE_RE.split(answer.strip()):
        sent = sent.strip()
        if not sent:
            continue
        start, end = locate_span(answer, sent)
        items.append(SplitItem(text=sent, type="claim", not_a_claim_reason=None, start=start, end=end))
    return items


def _span_dict(item: SplitItem) -> dict | None:
    if item.start is None:
        return None
    return {"start": item.start, "end": item.end}


def _claim_dict(idx: int, item: SplitItem, verdict: Verdict, retrieved: list) -> dict:
    return {
        "id": f"c{idx}",
        "text": item.text,
        "span": _span_dict(item),
        "type": "claim",
        "verdict": verdict.verdict,
        "reasoning": verdict.reasoning,
        "evidence_span": verdict.evidence_span,
        "evidence_source": verdict.evidence_source,
        "downgraded": verdict.downgraded,
        "not_a_claim_reason": None,
        "retrieved": [{"source": c.source, "text": c.text, "score": round(score, 4)} for c, score in retrieved],
    }


def _not_a_claim_dict(idx: int, item: SplitItem) -> dict:
    return {
        "id": f"c{idx}",
        "text": item.text,
        "span": _span_dict(item),
        "type": "not_a_claim",
        "verdict": "not_a_claim",
        "reasoning": None,
        "evidence_span": None,
        "evidence_source": None,
        "downgraded": False,
        "not_a_claim_reason": item.not_a_claim_reason,
        "retrieved": [],
    }


def _unevaluated_dict(idx: int, item: SplitItem, retrieved: list) -> dict:
    """--no-llm mode: retrieval ran, nothing was judged. verdict is null,
    not a 6th taxonomy value - the frontend renders this as a distinct
    'not evaluated' state, never disguised as one of the 5 real verdicts."""
    return {
        "id": f"c{idx}",
        "text": item.text,
        "span": _span_dict(item),
        "type": "claim",
        "verdict": None,
        "reasoning": None,
        "evidence_span": None,
        "evidence_source": None,
        "downgraded": False,
        "not_a_claim_reason": None,
        "retrieved": [{"source": c.source, "text": c.text, "score": round(score, 4)} for c, score in retrieved],
    }


def run_pipeline(answer: str, sources: list[Source], no_llm: bool = False, model: str = CHAT_MODEL) -> dict:
    t_start = time.perf_counter()
    timing: dict[str, float] = {}

    chunks = []
    for src in sources:
        chunks.extend(chunk_text(src.name, src.text))

    if no_llm:
        items = naive_sentence_split(answer)
        t0 = time.perf_counter()
        embed_all(chunks)
        claim_vectors = [embed(it.text) for it in items]
        timing["embed_ms"] = (time.perf_counter() - t0) * 1000
        results = [
            _unevaluated_dict(i, it, top_k(vec, chunks)) for i, (it, vec) in enumerate(zip(items, claim_vectors))
        ]
    else:
        t0 = time.perf_counter()
        items = split_claims(answer, model=model)
        timing["split_ms"] = (time.perf_counter() - t0) * 1000

        claim_items = [it for it in items if it.type == "claim"]
        not_claim_items = [it for it in items if it.type != "claim"]

        t1 = time.perf_counter()
        embed_all(chunks)
        claim_vectors = [embed(it.text) for it in claim_items]
        timing["embed_ms"] = (time.perf_counter() - t1) * 1000

        t2 = time.perf_counter()
        results = []
        for i, (it, vec) in enumerate(zip(claim_items, claim_vectors)):
            retrieved = top_k(vec, chunks)
            verdict = judge_claim(it.text, [c for c, _score in retrieved], model=model)
            results.append(_claim_dict(i, it, verdict, retrieved))
        timing["judge_ms"] = (time.perf_counter() - t2) * 1000

        offset = len(results)
        for j, it in enumerate(not_claim_items):
            results.append(_not_a_claim_dict(offset + j, it))

        results.sort(key=lambda r: r["span"]["start"] if r["span"] else 10**9)

    timing["total_ms"] = (time.perf_counter() - t_start) * 1000
    counts = Counter(r["verdict"] if r["verdict"] else "not_evaluated" for r in results)

    return {
        "answer": answer,
        "sources": [{"name": s.name, "chars": len(s.text)} for s in sources],
        "claims": results,
        "counts": dict(counts),
        "timing": {k: round(v, 1) for k, v in timing.items()},
        "no_llm": no_llm,
    }


def reevaluate_claim(claim_text: str, sources: list[Source], model: str = CHAT_MODEL) -> dict:
    """Honesty requirement: retrieval can miss, so let the user re-run a
    claim against the FULL source text instead of the top-k retrieved
    slice. Bypasses retrieval entirely - the judge sees each whole source
    (capped to keep it inside a small model's context window)."""
    from retrieve import Chunk

    CAP = 6000  # chars per source; ponytail: a hard cap, not a token counter -
    # raise if sources routinely get truncated before the relevant part.
    full_chunks = [Chunk(source=s.name, text=s.text[:CAP], index=0, vector=[]) for s in sources]
    verdict = judge_claim(claim_text, full_chunks, model=model)
    return {
        "verdict": verdict.verdict,
        "reasoning": verdict.reasoning,
        "evidence_span": verdict.evidence_span,
        "evidence_source": verdict.evidence_source,
        "downgraded": verdict.downgraded,
    }
