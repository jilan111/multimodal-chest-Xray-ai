"""Build the QA dataset from the MIMIC-CXR CSV.

Usage:
    python scripts/build_qa_dataset.py \
        --csv data/raw/mimic_cxr.csv \
        --out data/processed/qa_dataset.jsonl \
        --strategy local \
        --limit 1000
"""

from __future__ import annotations

import argparse
from pathlib import Path

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.qa_builder import build_qa_pairs, write_jsonl
from src.data.dataset import load_reports, train_val_test_split
from src.utils.config import PATHS
from src.utils.logging_utils import get_logger

log = get_logger(__name__)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--csv", type=Path, default=PATHS.data_raw / "mimic_cxr.csv")
    p.add_argument("--out", type=Path, default=PATHS.qa_dataset)
    p.add_argument(
        "--strategy",
        choices=["local", "llm"],
        default="local",
        help="local=deterministic offline templates; llm=use OpenAI API",
    )
    p.add_argument("--questions-per-category", type=int, default=2)
    p.add_argument("--limit", type=int, default=None, help="Cap rows for quick runs")
    p.add_argument(
        "--split",
        action="store_true",
        help="Also write train/val/test JSONL splits next to --out",
    )
    p.add_argument("--image-root", type=Path, default=None)
    args = p.parse_args()

    df = load_reports(csv_path=args.csv, image_root=args.image_root, limit=args.limit)

    if args.split:
        train, val, test = train_val_test_split(df)
        for name, sub in (("train", train), ("val", val), ("test", test)):
            pairs = build_qa_pairs(
                sub,
                strategy=args.strategy,
                questions_per_category=args.questions_per_category,
            )
            out = args.out.with_name(args.out.stem + f".{name}.jsonl")
            write_jsonl(pairs, out)
    else:
        pairs = build_qa_pairs(
            df,
            strategy=args.strategy,
            questions_per_category=args.questions_per_category,
        )
        write_jsonl(pairs, args.out)


if __name__ == "__main__":
    main()
