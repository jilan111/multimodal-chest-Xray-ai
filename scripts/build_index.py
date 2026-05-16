"""Build a retrieval index over the MIMIC-CXR corpus.

Examples:

    # ColPali, sentence-level index (used by both modes)
    python scripts/build_index.py --retriever colpali --corpus sentence

    # CLIP, image-level index (for the comparison study)
    python scripts/build_index.py --retriever clip --corpus image --out data/index/clip
"""

from __future__ import annotations

import argparse
from pathlib import Path

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.dataset import load_reports
from src.models.registry import get_retriever
from src.qa.index import build_image_index, build_sentence_index
from src.utils.config import PATHS
from src.utils.logging_utils import get_logger

log = get_logger(__name__)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--csv", type=Path, default=PATHS.data_raw / "mimic_cxr.csv")
    p.add_argument(
        "--retriever",
        choices=["colpali", "clip", "stub"],
        default="colpali",
    )
    p.add_argument("--corpus", choices=["image", "sentence"], default="sentence")
    p.add_argument("--out", type=Path, default=None)
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--image-root", type=Path, default=None)
    args = p.parse_args()

    out_dir = args.out or (PATHS.index_dir / f"{args.retriever}_{args.corpus}")
    df = load_reports(csv_path=args.csv, image_root=args.image_root, limit=args.limit)
    retriever = get_retriever(args.retriever)

    if args.corpus == "image":
        build_image_index(df, retriever, out_dir=out_dir)
    else:
        build_sentence_index(df, retriever, out_dir=out_dir)
    log.info("Index written to %s", out_dir)


if __name__ == "__main__":
    main()
