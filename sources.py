"""Load sources: txt/md/pdf files, pasted text, Claude Code / ChatGPT
conversation JSON (tool results only), and explicit opt-in URL fetch.

No silent egress: a URL is only ever fetched if the caller passes
allow_url_fetch=True. Given a URL without that flag, we raise instead of
quietly reaching out to the network.
"""
from __future__ import annotations

import json
import re
import subprocess
import urllib.request
from dataclasses import dataclass
from html.parser import HTMLParser
from pathlib import Path

USER_AGENT = "claimcheck/0.1 (local research tool; explicit opt-in fetch)"


@dataclass
class Source:
    name: str
    text: str


class _TextExtractor(HTMLParser):
    """Minimal stdlib HTML-to-text: drop script/style, keep everything else."""

    def __init__(self) -> None:
        super().__init__()
        self._skip = 0
        self.parts: list[str] = []

    def handle_starttag(self, tag, attrs):
        if tag in ("script", "style"):
            self._skip += 1

    def handle_endtag(self, tag):
        if tag in ("script", "style") and self._skip:
            self._skip -= 1

    def handle_data(self, data):
        if not self._skip:
            self.parts.append(data)


def load_file(path: str) -> Source:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"source file not found: {path}")
    suffix = p.suffix.lower()
    if suffix == ".pdf":
        text = _load_pdf(p)
    else:
        text = p.read_text(encoding="utf-8", errors="replace")
    return Source(name=p.name, text=text)


def _load_pdf(path: Path) -> str:
    """Shell out to poppler's pdftotext (already-installed native tool -
    no need to add a Python PDF dependency for this)."""
    try:
        result = subprocess.run(
            ["pdftotext", "-layout", str(path), "-"],
            capture_output=True,
            text=True,
            timeout=60,
            check=True,
        )
    except FileNotFoundError as e:
        raise RuntimeError(
            "pdftotext not found. Install poppler (`brew install poppler`) to read PDFs."
        ) from e
    except subprocess.CalledProcessError as e:
        raise RuntimeError(f"pdftotext failed on {path}: {e.stderr}") from e
    return result.stdout


def load_pasted(text: str, name: str = "pasted") -> Source:
    return Source(name=name, text=text)


def fetch_url(url: str, allow_url_fetch: bool = False) -> Source:
    if not allow_url_fetch:
        raise PermissionError(
            f"Refusing to fetch {url!r}: URL fetch is opt-in only. Pass --allow-url-fetch."
        )
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=20) as resp:
        raw = resp.read().decode("utf-8", errors="replace")
    extractor = _TextExtractor()
    extractor.feed(raw)
    text = re.sub(r"\n\s*\n+", "\n\n", "".join(extractor.parts)).strip()
    return Source(name=url, text=text)


# --- Claude Code / ChatGPT conversation JSON -> sources from tool results ---


def load_conversation(path: str) -> list[Source]:
    p = Path(path)
    raw = p.read_text(encoding="utf-8", errors="replace")
    records = _parse_jsonl_or_json(raw)
    if records and isinstance(records[0], dict) and "mapping" in records[0]:
        return _extract_chatgpt_sources(records[0])
    return _extract_claude_code_sources(records)


def _parse_jsonl_or_json(raw: str) -> list[dict]:
    stripped = raw.strip()
    if not stripped:
        return []
    if stripped.startswith("["):
        parsed = json.loads(stripped)
        return parsed if isinstance(parsed, list) else [parsed]
    if stripped.startswith("{") and "\n{" not in stripped:
        return [json.loads(stripped)]
    # JSONL: one JSON object per line (Claude Code session transcript format)
    records = []
    for line in stripped.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            records.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return records


def _block_text(content) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for block in content:
            if isinstance(block, dict) and block.get("type") == "text":
                parts.append(block.get("text", ""))
        return "\n".join(parts)
    return ""


def _extract_claude_code_sources(records: list[dict]) -> list[Source]:
    """Claude Code session JSONL: assistant messages carry tool_use blocks
    (id, name, input); the following user message carries matching
    tool_result blocks (tool_use_id, content). We pair them by id and
    treat each non-error tool_result's content as one source."""
    tool_names: dict[str, str] = {}
    sources: list[Source] = []
    seen_ids: set[str] = set()

    for rec in records:
        message = rec.get("message") if isinstance(rec, dict) else None
        if not isinstance(message, dict):
            continue
        content = message.get("content")
        if not isinstance(content, list):
            continue
        for block in content:
            if not isinstance(block, dict):
                continue
            if block.get("type") == "tool_use":
                tool_names[block.get("id", "")] = block.get("name", "tool")
            elif block.get("type") == "tool_result":
                if block.get("is_error"):
                    continue
                tool_use_id = block.get("tool_use_id", "")
                text = _block_text(block.get("content"))
                if not text.strip():
                    continue
                key = tool_use_id or f"idx{len(sources)}"
                if key in seen_ids:
                    continue
                seen_ids.add(key)
                name = tool_names.get(tool_use_id, "tool_result")
                sources.append(Source(name=f"{name}#{len(sources)+1}", text=text))
    return sources


def _extract_chatgpt_sources(export: dict) -> list[Source]:
    """ChatGPT conversations.json export: a mapping of node_id -> node,
    each node holding a message with author.role and content.parts.
    Tool/function-role messages are treated as sources (they carry
    whatever a browsing/code/plugin tool returned)."""
    mapping = export.get("mapping", {})
    sources: list[Source] = []
    for node in mapping.values():
        if not isinstance(node, dict):
            continue
        message = node.get("message")
        if not isinstance(message, dict):
            continue
        author = message.get("author") or {}
        role = author.get("role")
        if role not in ("tool", "function"):
            continue
        content = message.get("content") or {}
        parts = content.get("parts") or []
        text = "\n".join(p for p in parts if isinstance(p, str))
        if not text.strip():
            continue
        tool_name = author.get("name") or "tool"
        sources.append(Source(name=f"{tool_name}#{len(sources)+1}", text=text))
    return sources
