"""Chunk sources, embed with nomic-embed-text, cosine top-k per claim.

NO generative model call in here - deterministic and fast. This is the
heavy lifting: every chunk and every claim gets embedded once, up front,
so retrieval itself is pure arithmetic (dot products over pre-computed
vectors) with zero further Ollama round-trips.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

from ollama_client import embed

CHUNK_WORDS = 120
CHUNK_OVERLAP_WORDS = 20
TOP_K = 3


@dataclass
class Chunk:
    source: str
    text: str
    index: int
    vector: list[float] = field(default_factory=list)


def chunk_text(source_name: str, text: str) -> list[Chunk]:
    """Fixed-size word-window chunking with overlap. Splits on whitespace
    so it never cuts mid-word. Simple beats clever at this scale."""
    words = text.split()
    if not words:
        return []
    chunks: list[Chunk] = []
    step = CHUNK_WORDS - CHUNK_OVERLAP_WORDS
    i = 0
    idx = 0
    while i < len(words):
        piece = " ".join(words[i : i + CHUNK_WORDS])
        chunks.append(Chunk(source=source_name, text=piece, index=idx))
        idx += 1
        if i + CHUNK_WORDS >= len(words):
            break
        i += step
    return chunks


def embed_all(chunks: list[Chunk]) -> None:
    """Mutates chunks in place, filling .vector. Call this once for ALL
    sources before any judge.py calls - see module docstring."""
    for c in chunks:
        c.vector = embed(c.text)


def cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na == 0 or nb == 0:
        return 0.0
    return dot / (na * nb)


def top_k(claim_vector: list[float], chunks: list[Chunk], k: int = TOP_K) -> list[tuple[Chunk, float]]:
    scored = [(c, cosine(claim_vector, c.vector)) for c in chunks]
    scored.sort(key=lambda pair: pair[1], reverse=True)
    return scored[:k]
