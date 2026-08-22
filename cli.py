#!/usr/bin/env python3
"""claimcheck CLI: check an AI answer against its sources, or serve the UI."""
from __future__ import annotations

import argparse
import json
import sys

from ollama_client import CHAT_MODEL, OllamaError
from pipeline import run_pipeline
from sources import Source, fetch_url, load_conversation, load_file, load_pasted

VERDICT_COLOR = {
    "supported": "\033[32m",  # green
    "partial": "\033[33m",  # amber
    "unsupported": "\033[36m",  # cyan - neutral, NOT red: unsupported != false
    "contradicted": "\033[31m",  # red
    "not_a_claim": "\033[2m",  # dim
    None: "\033[2m",
}
RESET = "\033[0m"

VERDICT_LABEL = {
    "supported": "SUPPORTED",
    "partial": "PARTIAL",
    "unsupported": "UNSUPPORTED (not in sources)",
    "contradicted": "CONTRADICTED",
    "not_a_claim": "not a claim",
    None: "not evaluated (--no-llm)",
}


def _gather_sources(args) -> list[Source]:
    out: list[Source] = []
    for s in args.sources or []:
        if s.startswith("http://") or s.startswith("https://"):
            out.append(fetch_url(s, allow_url_fetch=args.allow_url_fetch))
        else:
            out.append(load_file(s))
    if args.conversation:
        convo_sources = load_conversation(args.conversation)
        if not convo_sources:
            print(
                f"warning: no tool_result content found in {args.conversation}",
                file=sys.stderr,
            )
        out.extend(convo_sources)
    return out


def cmd_check(args) -> int:
    if args.answer_file:
        answer = open(args.answer_file, encoding="utf-8").read()
    elif args.answer:
        answer = args.answer
    else:
        answer = sys.stdin.read()

    try:
        sources = _gather_sources(args)
    except (FileNotFoundError, PermissionError, RuntimeError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    if not sources:
        print("warning: no sources given - every claim will retrieve nothing.", file=sys.stderr)

    try:
        result = run_pipeline(answer, sources, no_llm=args.no_llm, model=args.model)
    except OllamaError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1

    if args.json:
        print(json.dumps(result, indent=2))
        return 0

    _print_human(result)
    return 0


def _print_human(result: dict) -> None:
    print(f"\n{len(result['claims'])} items | {result['timing']}\n")
    for c in result["claims"]:
        color = VERDICT_COLOR.get(c["verdict"])
        label = VERDICT_LABEL.get(c["verdict"])
        print(f"{color}[{label}]{RESET} {c['text']}")
        if c["evidence_span"]:
            print(f"    evidence ({c['evidence_source']}): “{c['evidence_span']}”")
        if c["reasoning"]:
            print(f"    reasoning: {c['reasoning']}")
        if c["not_a_claim_reason"]:
            print(f"    ({c['not_a_claim_reason']})")
        print()

    print("--- counts (honest, including not_a_claim / not_evaluated) ---")
    for k, v in result["counts"].items():
        print(f"  {k}: {v}")


def cmd_serve(args) -> int:
    from server import serve

    serve(port=args.port, model=args.model)
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(prog="claimcheck")
    sub = parser.add_subparsers(dest="command", required=True)

    check = sub.add_parser("check", help="check an answer against sources")
    check.add_argument("--answer", help="the AI answer text (inline)")
    check.add_argument("--answer-file", help="path to a file containing the answer")
    check.add_argument("--sources", nargs="+", help="source files (txt/md/pdf) or URLs")
    check.add_argument(
        "--conversation", help="Claude Code session JSONL or ChatGPT conversations.json export"
    )
    check.add_argument("--allow-url-fetch", action="store_true", help="allow fetching http(s) sources")
    check.add_argument("--no-llm", action="store_true", help="retrieval only, no verdicts")
    check.add_argument("--json", action="store_true", help="print raw JSON instead of formatted text")
    check.add_argument("--model", default=CHAT_MODEL)
    check.set_defaults(func=cmd_check)

    serve_cmd = sub.add_parser("serve", help="serve the local web UI")
    serve_cmd.add_argument("--port", type=int, default=8420)
    serve_cmd.add_argument("--model", default=CHAT_MODEL)
    serve_cmd.set_defaults(func=cmd_serve)

    args = parser.parse_args()
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
