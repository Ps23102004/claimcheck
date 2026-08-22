"""Split an AI answer into individual verifiable claims (model call).

One verifiable assertion per claim; compound sentences split. Opinions,
hedges, questions, and instructions are marked not_a_claim here (not
forced through the judge) - they never get embedded or judged, since
there is nothing to check them against.
"""
from __future__ import annotations

import difflib
import re
from dataclasses import dataclass

from ollama_client import CHAT_MODEL, chat_json

SYSTEM_PROMPT = """You split an AI-generated answer into individual factual claims.

Rules:
- One verifiable assertion per item. Split compound sentences ("X did A and B in \
1990" -> two items) into separate claims.
- Quote each claim VERBATIM from the answer - copy the exact substring, do not \
paraphrase, do not fix grammar, do not merge/reorder words.
- Opinions, hedges ("might", "could", "I think"), questions, and instructions/requests \
are not factual claims. Mark them "not_a_claim" instead of forcing a verdict.
- Skip pure filler with no propositional content (greetings, "Here's the answer:").

Return ONLY a JSON object: {"items": [{"text": "<verbatim substring>", \
"type": "claim" | "not_a_claim", "not_a_claim_reason": "<opinion|hedge|question|\
instruction|null>"}]}
No prose outside the JSON."""


@dataclass
class SplitItem:
    text: str
    type: str  # "claim" | "not_a_claim"
    not_a_claim_reason: str | None
    start: int | None  # char offset into the original answer, or None if unlocatable
    end: int | None


def _normalize(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip()


def _locate(answer: str, claim_text: str) -> tuple[int, int] | tuple[None, None]:
    """Find claim_text's span in answer. Try exact, then whitespace-normalized,
    then a fuzzy near-match. Never fabricate a span - return None if we can't
    honestly locate it (caller still keeps the claim, just can't underline it)."""
    idx = answer.find(claim_text)
    if idx != -1:
        return idx, idx + len(claim_text)

    norm_answer = _normalize(answer)
    norm_claim = _normalize(claim_text)
    idx = norm_answer.find(norm_claim)
    if idx != -1:
        # map back to original offsets by walking through original text
        return _map_normalized_span(answer, idx, idx + len(norm_claim))

    # fuzzy fallback: find best matching block of similar length
    matcher = difflib.SequenceMatcher(None, answer, claim_text)
    match = matcher.find_longest_match(0, len(answer), 0, len(claim_text))
    if match.size >= max(8, len(claim_text) * 0.6):
        return match.a, match.a + match.size
    return None, None


def _map_normalized_span(original: str, norm_start: int, norm_end: int) -> tuple[int, int]:
    """Map an offset range in whitespace-collapsed(original) back to offsets
    in original, by re-walking original and counting collapsed characters."""
    orig_pos = 0
    collapsed_pos = 0
    start_orig = end_orig = None
    prev_was_space = True  # treat leading whitespace as already-collapsed
    for ch in original:
        if ch.isspace():
            if not prev_was_space:
                if collapsed_pos == norm_start and start_orig is None:
                    start_orig = orig_pos
                collapsed_pos += 1
            prev_was_space = True
        else:
            if collapsed_pos == norm_start and start_orig is None:
                start_orig = orig_pos
            collapsed_pos += 1
            prev_was_space = False
        orig_pos += 1
        if collapsed_pos == norm_end and end_orig is None:
            end_orig = orig_pos
    if start_orig is None:
        start_orig = 0
    if end_orig is None:
        end_orig = len(original)
    return start_orig, end_orig


def split_claims(answer: str, model: str = CHAT_MODEL) -> list[SplitItem]:
    result = chat_json(SYSTEM_PROMPT, answer, model=model)
    # Defensive: small models drift from the exact requested schema - observed
    # gemma4:e2b-mlx splitting output into two top-level arrays ("items" and
    # "items_not_a_claim") instead of one, despite the prompt asking for one
    # "items" list. Gather every top-level list value rather than trusting a
    # single key name, so schema drift doesn't silently drop claims.
    if isinstance(result, list):
        items = result
    elif isinstance(result, dict):
        items = [entry for value in result.values() if isinstance(value, list) for entry in value]
    else:
        items = None
    if not items:
        raise ValueError(f"split model returned unexpected shape: {result!r}")

    out: list[SplitItem] = []
    for raw in items:
        text = (raw.get("text") or "").strip()
        if not text:
            continue
        item_type = raw.get("type") if raw.get("type") in ("claim", "not_a_claim") else "claim"
        start, end = _locate(answer, text)
        out.append(
            SplitItem(
                text=text,
                type=item_type,
                not_a_claim_reason=raw.get("not_a_claim_reason"),
                start=start,
                end=end,
            )
        )
    return out
