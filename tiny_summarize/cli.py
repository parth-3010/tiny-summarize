"""Command-line interface for tiny-summarize."""

from __future__ import annotations

import argparse
import json
import sys

from .summarize import METHODS, summarize


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="tiny-summarize",
        description="Extractive summarization with TextRank, TF-IDF, or lead baselines.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    run = sub.add_parser("summarize", help="summarize a text file (or stdin with -)")
    run.add_argument("file", help="path to a UTF-8 text file, or - for stdin")
    run.add_argument("--ratio", type=float, default=0.3, help="fraction of sentences to keep (default 0.3)")
    run.add_argument("--sentences", type=int, default=None, help="keep at most this many sentences")
    run.add_argument("--words", type=int, default=None, help="keep at most roughly this many words")
    run.add_argument("--method", choices=METHODS, default="textrank", help="scoring method (default textrank)")
    run.add_argument("--diversity", type=float, default=0.7, help="MMR diversity weight between 0 and 1 (default 0.7)")
    run.add_argument("--json", action="store_true", help="emit JSON instead of plain text")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.file == "-":
        text = sys.stdin.read()
    else:
        try:
            with open(args.file, "r", encoding="utf-8") as handle:
                text = handle.read()
        except (OSError, UnicodeDecodeError) as exc:
            parser.error(f"cannot read {args.file}: {exc}")

    try:
        result = summarize(
            text,
            ratio=args.ratio,
            max_sentences=args.sentences,
            max_words=args.words,
            method=args.method,
            diversity=args.diversity,
        )
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    if args.json:
        payload = {
            "summary": result.text,
            "sentences": result.sentences,
            "indices": result.indices,
            "scores": result.scores,
            "method": result.method,
            "total_sentences": result.total_sentences,
            "kept_sentences": len(result.sentences),
        }
        print(json.dumps(payload, indent=2, ensure_ascii=False))
    else:
        print(result.text)
    return 0
