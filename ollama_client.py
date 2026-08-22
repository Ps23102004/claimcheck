"""Thin stdlib client for local Ollama. No third-party deps.

Two documented footguns this defends against:
  - gemma4:e2b-mlx has thinking mode ON by default; without "think": false
    it returns an EMPTY response, HTTP 200, no error.
  - small models wrap JSON in ```json fences even with format:"json".
"""
from __future__ import annotations

import json
import re
import urllib.error
import urllib.request

OLLAMA_URL = "http://127.0.0.1:11434"
CHAT_MODEL = "gemma4:e2b-mlx"
EMBED_MODEL = "nomic-embed-text:latest"

_FENCE_RE = re.compile(r"^```(?:json)?\s*|\s*```$", re.MULTILINE)


class OllamaError(RuntimeError):
    """Raised on connection failure, non-200, or unparseable/empty output."""


def _post(path: str, payload: dict, timeout: float = 120.0) -> dict:
    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        f"{OLLAMA_URL}{path}", data=body, headers={"Content-Type": "application/json"}
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except (urllib.error.URLError, OSError) as e:
        # OSError also catches raw TimeoutError, which a read-phase socket
        # timeout raises unwrapped (URLError alone misses it) - observed live
        # when a concurrent process was saturating the shared, single-model
        # Ollama daemon (OLLAMA_MAX_LOADED_MODELS=1) during this call.
        raise OllamaError(
            f"Cannot reach Ollama at {OLLAMA_URL}{path} within {timeout}s: {e}. "
            "Is `ollama serve` running, are the models present (check `ollama list` "
            "- a detached external models volume will make Ollama see zero models), "
            "and is another process saturating the single loaded-model slot?"
        ) from e
    except json.JSONDecodeError as e:
        raise OllamaError(f"Ollama returned non-JSON from {path}: {e}") from e


def strip_json_fence(text: str) -> str:
    """Strip a ```json ... ``` (or bare ```) fence some small models add
    even when format:"json" is requested. Defensive, never silent past this."""
    return _FENCE_RE.sub("", text.strip()).strip()


def chat_json(system: str, user: str, model: str = CHAT_MODEL, timeout: float = 120.0) -> dict | list:
    """Call /api/chat with think:false and format:"json", return parsed JSON.

    Raises OllamaError loudly on empty output or parse failure - never
    returns a silently-guessed fallback.
    """
    resp = _post(
        "/api/chat",
        {
            "model": model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "format": "json",
            "stream": False,
            "think": False,  # without this, gemma4:e2b-mlx returns "" 100% of the time
        },
        timeout=timeout,
    )
    if "error" in resp:
        raise OllamaError(f"Ollama /api/chat error: {resp['error']}")
    raw = (resp.get("message") or {}).get("content", "")
    if not raw or not raw.strip():
        raise OllamaError(
            f"Ollama returned an EMPTY response from model={model!r}. "
            "Most likely cause: thinking mode ate the output despite think:false, "
            "or the model isn't loaded (check `ollama list` / the models volume)."
        )
    cleaned = strip_json_fence(raw)
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError as e:
        raise OllamaError(
            f"Could not parse JSON from model={model!r} output "
            f"(after stripping code fences): {e}\n--- raw output ---\n{raw[:2000]}"
        ) from e


def embed(text: str, model: str = EMBED_MODEL, timeout: float = 60.0) -> list[float]:
    """Call /api/embeddings for one text. No model reasoning involved -
    deterministic. Caller is responsible for batching ALL embed calls
    before any chat_json calls, per the single-loaded-model constraint."""
    resp = _post("/api/embeddings", {"model": model, "prompt": text}, timeout=timeout)
    if "error" in resp:
        raise OllamaError(f"Ollama /api/embeddings error: {resp['error']}")
    vec = resp.get("embedding")
    if not vec:
        raise OllamaError(f"Ollama returned no embedding for model={model!r}")
    return vec
