"""CLI for rag-mmr-diversifier."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from . import __version__
from .core import Candidate, explain_mmr, mmr_select


def build_parser():
    p = argparse.ArgumentParser(
        prog="rag-mmr-diversifier", description="Select diverse top chunks with MMR."
    )
    p.add_argument("corpus", type=Path, help="JSONL with id/text/relevance")
    p.add_argument("--top-k", type=int, default=5)
    p.add_argument("--lambda", dest="lambda_mult", type=float, default=0.7)
    p.add_argument("--json", action="store_true")
    p.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    return p


def main(argv=None):
    args = build_parser().parse_args(argv)
    try:
        candidates = []
        for line in args.corpus.read_text(encoding="utf-8").splitlines():
            if line.strip():
                data = json.loads(line)
                candidates.append(
                    Candidate(
                        str(data["id"]),
                        str(data.get("text", "")),
                        float(data.get("relevance", data.get("score", 0))),
                    )
                )
        selected = mmr_select(candidates, args.top_k, args.lambda_mult)
        ids = [c.id for c in selected]
        if args.json:
            print(
                json.dumps(
                    {
                        "selected": ids,
                        "explanation": explain_mmr(candidates, ids, args.lambda_mult),
                    },
                    indent=2,
                )
            )
        else:
            print("\n".join(ids))
        return 0
    except Exception as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
