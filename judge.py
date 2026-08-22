"""Judge each claim against its retrieved chunks (model call).

Given claim + retrieved chunks ONLY - the judge never sees the full
source, so it can't cheat by "remembering" something outside what
retrieval actually surfaced.

Enforcement (in code, not just prompt): supported/partial/contradicted
MUST carry an evidence_span that is a real, verbatim substring of one of
the retrieved chunks. If the model can't produce one, the verdict is not
shown as claimed - it's downgraded to unsupported with a note, because a
verdict without evidence is not a verdict.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

from ollama_client import CHAT_MODEL, chat_json

VERDICTS_REQUIRING_EVIDENCE = {"supported", "partial", "contradicted"}
ALL_VERDICTS = VERDICTS_REQUIRING_EVIDENCE | {"unsupported"}

SYSTEM_PROMPT = """You judge whether a single claim is backed by the given source \
excerpts. You only know what's in the excerpts below - nothing else.

Verdicts (pick exactly one):
- supported: the excerpts state this.
- partial: the excerpts state part of it; some detail is not covered.
- unsupported: the excerpts don't address this claim either way. This is NOT the \
same as false - it means "not found in what I was given."
- contradicted: the excerpts say something incompatible with this claim.

If verdict is supported, partial, or contradicted, you MUST include evidence_span: \
an EXACT VERBATIM substring copied character-for-character from one of the excerpts \
(not paraphrased) that backs your verdict. If you cannot find such a substring, use \
verdict "unsupported" instead.

If verdict is unsupported, set evidence_span to null.

Return ONLY JSON: {"verdict": "supported"|"partial"|"unsupported"|"contradicted", \
"evidence_span": "<verbatim quote or null>", "reasoning": "<one short sentence>"}
No prose outside the JSON."""


@dataclass
class Verdict:
    verdict: str
    evidence_span: str | None
    evidence_source: str | None
    reasoning: str
    downgraded: bool = False  # True if we overrode a claimed-but-unverifiable span


def _normalize_ws(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip()


def _find_span_source(evidence_span: str, chunks: list) -> str | None:
    """Which chunk actually contains this exact span, verbatim? None if none do.

    Tries an exact substring match first, then a whitespace-normalized match
    (a model quoting real chunk text can still wrap/collapse whitespace
    differently than the source) - never a fuzzy/approximate match, since
    that would defeat the point of requiring a verbatim quote."""
    for c in chunks:
        if evidence_span in c.text:
            return c.source
    normalized_span = _normalize_ws(evidence_span)
    for c in chunks:
        if normalized_span in _normalize_ws(c.text):
            return c.source
    return None


def judge_claim(claim_text: str, chunks: list, model: str = CHAT_MODEL) -> Verdict:
    if not chunks:
        return Verdict(
            verdict="unsupported",
            evidence_span=None,
            evidence_source=None,
            reasoning="No source chunks were retrieved for this claim.",
        )

    excerpts = "\n\n".join(f"[{i+1}] ({c.source}) {c.text}" for i, c in enumerate(chunks))
    user = f'Claim: "{claim_text}"\n\nSource excerpts:\n{excerpts}'

    result = chat_json(SYSTEM_PROMPT, user, model=model)
    if not isinstance(result, dict):
        raise ValueError(f"judge model returned unexpected shape: {result!r}")

    verdict = result.get("verdict")
    span = result.get("evidence_span")
    reasoning = (result.get("reasoning") or "").strip()

    if verdict not in ALL_VERDICTS:
        # Model returned garbage outside the fixed taxonomy - never invent a
        # verdict it didn't earn. Treat as unsupported and say so plainly.
        return Verdict(
            verdict="unsupported",
            evidence_span=None,
            evidence_source=None,
            reasoning=f"Model returned an invalid verdict ({verdict!r}); treated as unsupported.",
            downgraded=True,
        )

    if verdict in VERDICTS_REQUIRING_EVIDENCE:
        span = (span or "").strip() if isinstance(span, str) else None
        source = _find_span_source(span, chunks) if span else None
        if not span or not source:
            # THE enforcement point: a verdict without a verifiable evidence
            # span is not shown as claimed. Downgrade rather than trust it.
            return Verdict(
                verdict="unsupported",
                evidence_span=None,
                evidence_source=None,
                reasoning=(
                    f"Model claimed '{verdict}' but did not produce a verbatim quote "
                    "found in the retrieved chunks; downgraded to unsupported rather "
                    "than shown unverified."
                ),
                downgraded=True,
            )
        return Verdict(verdict=verdict, evidence_span=span, evidence_source=source, reasoning=reasoning)

    return Verdict(verdict="unsupported", evidence_span=None, evidence_source=None, reasoning=reasoning)
