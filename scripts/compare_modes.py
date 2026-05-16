"""End-to-end comparison: Direct VLM vs RAG-augmented VLM on report generation.

This mirrors CXR-RePaiR-Gen's central experiment (retrieval-only vs RAG)
but uses MedGemma as the open-weights VLM and ColPali as the retriever.
We additionally compare ColPali-RAG vs CLIP-RAG so the assignment's
mandatory two-model comparison covers both halves of the pipeline.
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

from src.data.dataset import load_reports, train_val_test_split
from src.evaluation.metrics import evaluate_pairs
from src.models.registry import get_retriever, get_vlm
from src.qa.index import FaissIndex, build_sentence_index
from src.report_generation.generator import ReportGenerator
from src.utils.config import PATHS
from src.utils.logging_utils import get_logger

log = get_logger(__name__)


def _gen_for(
    name: str,
    generator: ReportGenerator,
    items: list[dict],
    mode: str,
) -> tuple[list[str], list[str]]:
    preds: list[str] = []
    refs: list[str] = []
    for row in tqdm(items, desc=name):
        try:
            res = generator.generate(row["image_path"], mode=mode)
        except (FileNotFoundError, OSError):
            continue
        preds.append(res.text)
        refs.append(row.get("report", ""))
    return preds, refs


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--csv", type=Path, default=PATHS.data_raw / "mimic_cxr.csv")
    p.add_argument("--limit", type=int, default=500, help="rows for index/test pool")
    p.add_argument("--n-test", type=int, default=50)
    p.add_argument(
        "--out", type=Path, default=PATHS.data_processed / "mode_comparison.json"
    )
    p.add_argument("--no-bertscore", action="store_true")
    args = p.parse_args()

    df = load_reports(csv_path=args.csv, limit=args.limit)
    train, val, test = train_val_test_split(df)
    test_items = test.head(args.n_test).to_dict("records")

    vlm = get_vlm("medgemma")

    # --- Index 1: ColPali sentences --------------------------------------
    log.info("Building ColPali sentence index")
    colpali = get_retriever("colpali")
    cp_index = build_sentence_index(train, colpali)

    # --- Index 2: CLIP sentences -----------------------------------------
    log.info("Building CLIP sentence index")
    clip = get_retriever("clip")
    clip_index = build_sentence_index(train, clip)

    runs = {
        "medgemma_direct": ReportGenerator(vlm),
        "medgemma_colpali_rag": ReportGenerator(vlm, retriever=colpali, index=cp_index),
        "medgemma_clip_rag": ReportGenerator(vlm, retriever=clip, index=clip_index),
    }

    summary: dict[str, dict] = {}
    for name, gen in runs.items():
        mode = "direct" if name.endswith("direct") else "rag"
        preds, refs = _gen_for(name, gen, test_items, mode)
        rep = evaluate_pairs(preds, refs, compute_bertscore=not args.no_bertscore)
        summary[name] = rep.to_dict()
        log.info("%s -> %s", name, summary[name])

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(summary, indent=2))
    log.info("Wrote comparison to %s", args.out)


if __name__ == "__main__":
    main()
