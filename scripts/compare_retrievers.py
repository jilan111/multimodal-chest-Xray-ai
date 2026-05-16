"""Head-to-head comparison: ColPali vs CLIP on retrieval quality.

For each query image, the index of the same study is treated as the
relevant document (self-retrieval). This gives a clean Recall@k / MRR
benchmark of visual representation quality on chest X-rays without
requiring expert relevance judgements.

The script writes a JSON report consumable by the demo app.
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from time import perf_counter
from typing import Iterable

import numpy as np
import pandas as pd
from PIL import Image
from tqdm import tqdm

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.dataset import load_reports
from src.evaluation.retrieval_metrics import evaluate_retrieval
from src.models.registry import get_retriever
from src.qa.index import FaissIndex, build_image_index
from src.utils.config import PATHS
from src.utils.logging_utils import get_logger

log = get_logger(__name__)


def _evaluate(retriever_name: str, df: pd.DataFrame, n_queries: int) -> dict:
    retriever = get_retriever(retriever_name)
    t0 = perf_counter()
    idx = build_image_index(df, retriever)
    index_time = perf_counter() - t0

    rng = random.Random(0)
    query_rows = df.sample(n=min(n_queries, len(df)), random_state=0).to_dict("records")

    ranked_ids: list[list[str]] = []
    relevant: list[set[str]] = []
    latencies: list[float] = []

    for row in tqdm(query_rows, desc=f"Querying {retriever_name}"):
        try:
            img = Image.open(row["image_path"]).convert("RGB")
        except (FileNotFoundError, OSError):
            continue
        t = perf_counter()
        q_emb = retriever.encode_image([img])[0]
        hits = idx.search(q_emb, k=10)
        latencies.append(perf_counter() - t)
        ranked_ids.append([h.record_id for h in hits])
        relevant.append({str(row["record_id"])})

    rep = evaluate_retrieval(ranked_ids, relevant).to_dict()
    rep["index_time_s"] = index_time
    rep["mean_query_latency_s"] = float(np.mean(latencies)) if latencies else 0.0
    rep["retriever"] = retriever_name
    return rep


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--csv", type=Path, default=PATHS.data_raw / "mimic_cxr.csv")
    p.add_argument("--limit", type=int, default=500)
    p.add_argument("--n-queries", type=int, default=100)
    p.add_argument(
        "--retrievers",
        nargs="+",
        default=["colpali", "clip"],
        choices=["colpali", "clip"],
    )
    p.add_argument(
        "--out", type=Path, default=PATHS.data_processed / "retriever_comparison.json"
    )
    args = p.parse_args()

    df = load_reports(csv_path=args.csv, limit=args.limit)

    reports: list[dict] = []
    for name in args.retrievers:
        try:
            reports.append(_evaluate(name, df, args.n_queries))
        except Exception as e:  # pragma: no cover
            log.exception("%s evaluation failed", name)
            reports.append({"retriever": name, "error": str(e)})

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(reports, indent=2))
    log.info("Wrote comparison to %s", args.out)
    for r in reports:
        log.info("%s -> %s", r.get("retriever"), r)


if __name__ == "__main__":
    main()
