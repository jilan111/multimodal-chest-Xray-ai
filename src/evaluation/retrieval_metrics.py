"""Retrieval-specific metrics used to compare ColPali vs CLIP."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class RetrievalReport:
    n_queries: int
    recall_at_1: float
    recall_at_5: float
    recall_at_10: float
    mrr: float

    def to_dict(self) -> dict:
        return {
            "n_queries": self.n_queries,
            "recall@1": self.recall_at_1,
            "recall@5": self.recall_at_5,
            "recall@10": self.recall_at_10,
            "mrr": self.mrr,
        }


def evaluate_retrieval(
    ranked_ids: list[list[str]], relevant_ids: list[set[str]], *, ks=(1, 5, 10)
) -> RetrievalReport:
    """Compute Recall@k and MRR.

    Args:
        ranked_ids: list of ranked record_id lists (one per query).
        relevant_ids: list of relevant record_id sets (one per query).
    """
    n = len(ranked_ids)
    recalls = {k: 0 for k in ks}
    rr_sum = 0.0
    for ranked, rel in zip(ranked_ids, relevant_ids):
        if not rel:
            continue
        for k in ks:
            if set(ranked[:k]) & rel:
                recalls[k] += 1
        for i, r in enumerate(ranked, 1):
            if r in rel:
                rr_sum += 1.0 / i
                break
    return RetrievalReport(
        n_queries=n,
        recall_at_1=recalls[1] / max(1, n),
        recall_at_5=recalls[5] / max(1, n),
        recall_at_10=recalls[10] / max(1, n),
        mrr=rr_sum / max(1, n),
    )
