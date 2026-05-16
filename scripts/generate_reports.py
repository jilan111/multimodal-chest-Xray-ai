"""Generate reports for a set of images and (optionally) score against references.

Usage:
    python scripts/generate_reports.py \
        --images data/raw/test_images.txt \
        --index data/index/colpali_sentence \
        --mode rag --out outputs/reports.jsonl

The --images file is a JSONL with one ``{"image_path": ..., "report": ...}``
per line (e.g. produced by ``train_val_test_split``).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from tqdm import tqdm

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.evaluation.metrics import evaluate_pairs
from src.models.registry import get_retriever, get_vlm
from src.qa.index import FaissIndex
from src.report_generation.generator import ReportGenerator
from src.utils.config import PATHS
from src.utils.logging_utils import get_logger

log = get_logger(__name__)


def _read_jsonl(path: Path) -> list[dict]:
    with path.open() as f:
        return [json.loads(l) for l in f if l.strip()]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--images", type=Path, required=True)
    p.add_argument(
        "--mode", choices=["direct", "rag", "structured"], default="rag"
    )
    p.add_argument("--index", type=Path, default=PATHS.index_dir / "colpali_sentence")
    p.add_argument("--retriever", choices=["colpali", "clip"], default="colpali")
    p.add_argument("--vlm", choices=["medgemma"], default="medgemma")
    p.add_argument("--out", type=Path, default=PATHS.data_processed / "report_predictions.jsonl")
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--no-bertscore", action="store_true")
    args = p.parse_args()

    items = _read_jsonl(args.images)
    if args.limit:
        items = items[: args.limit]

    vlm = get_vlm(args.vlm)
    retriever = index = None
    if args.mode != "direct":
        retriever = get_retriever(args.retriever)
        index = FaissIndex.load(args.index)

    gen = ReportGenerator(vlm, retriever=retriever, index=index)

    preds: list[str] = []
    refs: list[str] = []
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w") as f:
        for item in tqdm(items, desc="Generating reports"):
            res = gen.generate(item["image_path"], mode=args.mode)
            preds.append(res.text)
            refs.append(item.get("report", ""))
            f.write(json.dumps({"input": item, "result": res.to_dict()}) + "\n")

    report = evaluate_pairs(preds, refs, compute_bertscore=not args.no_bertscore)
    log.info("Eval: %s", report.to_dict())
    summary = args.out.with_suffix(".summary.json")
    summary.write_text(json.dumps(report.to_dict(), indent=2))
    log.info("Summary written to %s", summary)


if __name__ == "__main__":
    main()
