"""Lightweight CLI for both modes (alternative to the Streamlit app).

Examples:

    # Report generation (RAG mode)
    python -m app.cli report --image data/raw/img1.jpg \
        --index data/index/colpali_sentence --mode rag

    # QA mode
    python -m app.cli qa --image data/raw/img1.jpg \
        --question "Is there pleural effusion?" \
        --index data/index/colpali_sentence
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.models.registry import get_retriever, get_vlm
from src.qa.index import FaissIndex
from src.qa.pipeline import QAPipeline
from src.report_generation.generator import ReportGenerator


def _add_common(p):
    p.add_argument("--image", required=True, type=Path)
    p.add_argument("--vlm", default="medgemma")
    p.add_argument("--retriever", default="colpali")
    p.add_argument("--index", type=Path, default=None)
    p.add_argument("--top-k", type=int, default=5)
    p.add_argument("--temperature", type=float, default=0.2)
    p.add_argument("--max-new-tokens", type=int, default=256)


def main() -> None:
    p = argparse.ArgumentParser(prog="cxr-cli")
    sub = p.add_subparsers(dest="cmd", required=True)

    p_rep = sub.add_parser("report", help="generate a chest X-ray report")
    _add_common(p_rep)
    p_rep.add_argument("--mode", choices=["direct", "rag", "structured"], default="rag")

    p_qa = sub.add_parser("qa", help="answer a question about a chest X-ray")
    _add_common(p_qa)
    p_qa.add_argument("--question", required=True)

    args = p.parse_args()

    vlm = get_vlm(args.vlm)
    retriever = index = None
    if args.cmd == "qa" or args.mode != "direct":
        if args.index is None:
            print("--index is required for RAG / QA modes", file=sys.stderr)
            sys.exit(2)
        retriever = get_retriever(args.retriever)
        index = FaissIndex.load(args.index)

    if args.cmd == "report":
        gen = ReportGenerator(vlm, retriever=retriever, index=index, top_k=args.top_k)
        res = gen.generate(
            args.image,
            mode=args.mode,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
        )
        print(json.dumps(res.to_dict(), indent=2))
    else:
        pipe = QAPipeline(vlm, retriever, index, top_k=args.top_k)
        res = pipe.answer(
            args.image,
            args.question,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
        )
        print(json.dumps(res.to_dict(), indent=2))


if __name__ == "__main__":
    main()
