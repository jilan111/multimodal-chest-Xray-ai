"""Evaluation metrics shared by the report-generation and QA modes."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np


# --- Token-level n-gram metrics --------------------------------------------


def _tokenize(s: str) -> list[str]:
    return [t for t in s.lower().replace("/", " ").split() if t]


def bleu(predictions: list[str], references: list[str]) -> dict[str, float]:
    """Compute BLEU-1..4 with sacrebleu (corpus-level)."""
    try:
        from sacrebleu.metrics import BLEU
    except ImportError:  # pragma: no cover
        return {}
    scorer = BLEU(effective_order=True)
    score = scorer.corpus_score(predictions, [references])
    # sacrebleu reports a single BLEU-4 score; expose precisions explicitly.
    return {
        "bleu": float(score.score) / 100.0,
        **{f"bleu-{i+1}": float(p) / 100.0 for i, p in enumerate(score.precisions)},
    }


def rouge_l(predictions: list[str], references: list[str]) -> float:
    try:
        from rouge_score import rouge_scorer
    except ImportError:
        return float("nan")
    scorer = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)
    scores = [
        scorer.score(r, p)["rougeL"].fmeasure
        for p, r in zip(predictions, references)
    ]
    return float(np.mean(scores)) if scores else float("nan")


# --- Semantic / contextual metrics -----------------------------------------


def bertscore(
    predictions: list[str],
    references: list[str],
    *,
    model_type: str = "distilbert-base-uncased",
) -> float:
    try:
        from bert_score import score
    except ImportError:
        return float("nan")
    if not predictions:
        return float("nan")
    _, _, f1 = score(
        predictions, references, model_type=model_type, verbose=False
    )
    return float(f1.mean().item())


# --- Clinical entity overlap (lightweight, no RadGraph dependency) --------


CLINICAL_TERMS = [
    "atelectasis",
    "cardiomegaly",
    "consolidation",
    "edema",
    "fracture",
    "lesion",
    "opacity",
    "effusion",
    "pneumonia",
    "pneumothorax",
    "support device",
    "tube",
    "line",
    "pacemaker",
    "mass",
    "nodule",
    "congestion",
]


def _terms(text: str) -> set[str]:
    lo = text.lower()
    return {t for t in CLINICAL_TERMS if t in lo}


def clinical_term_f1(predictions: list[str], references: list[str]) -> float:
    if not predictions:
        return float("nan")
    f1s = []
    for p, r in zip(predictions, references):
        pred = _terms(p)
        ref = _terms(r)
        if not pred and not ref:
            f1s.append(1.0)
            continue
        tp = len(pred & ref)
        fp = len(pred - ref)
        fn = len(ref - pred)
        if tp == 0:
            f1s.append(0.0)
            continue
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1s.append(2 * precision * recall / (precision + recall))
    return float(np.mean(f1s))


# --- Aggregator ------------------------------------------------------------


@dataclass
class EvalReport:
    n: int
    bleu_1: float
    bleu_4: float
    rouge_l: float
    bertscore: float
    clinical_f1: float

    def to_dict(self) -> dict:
        return {
            "n": self.n,
            "bleu_1": self.bleu_1,
            "bleu_4": self.bleu_4,
            "rouge_l": self.rouge_l,
            "bertscore": self.bertscore,
            "clinical_f1": self.clinical_f1,
        }


def evaluate_pairs(
    predictions: list[str], references: list[str], *, compute_bertscore: bool = True
) -> EvalReport:
    b = bleu(predictions, references)
    bs = bertscore(predictions, references) if compute_bertscore else float("nan")
    return EvalReport(
        n=len(predictions),
        bleu_1=b.get("bleu-1", float("nan")),
        bleu_4=b.get("bleu", float("nan")),
        rouge_l=rouge_l(predictions, references),
        bertscore=bs,
        clinical_f1=clinical_term_f1(predictions, references),
    )
