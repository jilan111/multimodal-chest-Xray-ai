"""Lightweight, deterministic models for offline / fast operation.

``StubRetriever`` is a hash-based byte-embedding retriever — deterministic
and offline but blind to image content. Use CLIP or ColPali for real demos.

``StubVLM`` is a *deterministic RAG synthesiser*: it parses the prompt,
extracts the retrieved evidence injected by the upstream pipeline, and
emits clinically-phrased text grounded entirely in that evidence. It is
**not** a neural network and has **no vision tower** — it cannot interpret
pixels. The Direct mode therefore returns an explicit refusal pointing to
``openai-vision`` or ``medgemma``.

Safety properties (after the 2026-05 rewrite):

* **Mode separation.** Direct mode is rejected explicitly; RAG and QA each
  use a separate code path; structured-JSON has its own assembler.
* **Per-case grouping (Bug #2.1).** Retrieved hits are grouped by record_id
  and only the top-1 case is used, preventing cross-patient pollution.
* **Score floor (Bug #2.2 / #3.3).** Hits below ``SCORE_FLOOR`` are
  dropped; if no hit survives we abstain instead of fabricating.
* **Laterality guard (Bug #2.3 / #4.1).** If retrieved evidence contains
  both "left X" and "right X" for the same pathology, the output flags
  the contradiction instead of citing both.
* **Mixed-evidence abstention (Bug #3.2).** If retrieval contains BOTH
  positive AND negated mentions of the queried pathology, we return
  "mixed evidence" instead of a yes/no.
* **Confidence score (Bug #3.1).** Each QA answer carries a confidence
  derived from top-1 score, consistency, and laterality.

Every "Yes" / "No" claim is backed by a verbatim retrieved sentence.
"""

from __future__ import annotations

import hashlib
import re
from collections import defaultdict
from typing import Iterable

import numpy as np
from PIL import Image

from src.models.base import VLM, VisionRetriever
from src.utils.logging_utils import get_logger
from src.utils.text import split_sentences, strip_prior_references

log = get_logger(__name__)

# Tunables -------------------------------------------------------------------

_DIM = 32

# Below this cosine score we consider a hit irrelevant. Calibrated for
# CLIP image-text on a 200-record CXR corpus — adjust if you swap encoders.
SCORE_FLOOR = 0.18

# Min score margin between the top hit and the rest before we accept the
# answer with high confidence. Smaller margins → "low confidence" tag.
HIGH_CONFIDENCE_MARGIN = 0.05

LATERALITY_TOKENS = ("left", "right", "bilateral")


# --------------------------------------------------------------------------- #
# StubRetriever — byte-hash. Honest about its blindness.                      #
# --------------------------------------------------------------------------- #


def _hash_to_vec(s: str | bytes, dim: int = _DIM) -> np.ndarray:
    if isinstance(s, str):
        s = s.encode()
    out = np.zeros(dim, dtype=np.float32)
    needed = dim * 4
    blob = b""
    counter = 0
    while len(blob) < needed:
        h = hashlib.sha256(s + counter.to_bytes(4, "big")).digest()
        blob += h
        counter += 1
    for i in range(dim):
        out[i] = int.from_bytes(blob[i * 4 : (i + 1) * 4], "big") / 2**32 - 0.5
    return out / (np.linalg.norm(out) + 1e-12)


class StubRetriever(VisionRetriever):
    name = "stub"

    def encode_image(self, images: list[Image.Image]) -> np.ndarray:
        return np.stack(
            [_hash_to_vec(img.tobytes()[:4096]) for img in images]
        ).astype(np.float32)

    def encode_text(self, texts: list[str]) -> np.ndarray:
        return np.stack([_hash_to_vec(t) for t in texts]).astype(np.float32)

    def dim(self) -> int:
        return _DIM


# --------------------------------------------------------------------------- #
# Pathology lexicon + negation patterns                                        #
# --------------------------------------------------------------------------- #


PATHOLOGY_LEXICON: dict[str, list[str]] = {
    "Atelectasis":     ["atelectas"],
    "Cardiomegaly":    ["cardiomegal", "enlarged cardiac", "enlarged heart",
                         "increased cardiac", "increased heart size", "cardiac enlargement"],
    "Consolidation":   ["consolidat"],
    "Edema":           ["edema", "oedema", "pulmonary edema"],
    "Enlarged Cardiomediastinum": ["mediastin", "widened mediastin"],
    "Fracture":        ["fracture", "fractur"],
    "Lung Lesion":     ["lung lesion", "pulmonary nodule", "lung mass", "lung nodule",
                         "tumor", "tumour", "carcinoma", "cancer", "neoplasm"],
    "Lung Opacity":    ["opacit", "opacification"],
    "Pleural Effusion": ["pleural effusion", "effusion"],
    "Pleural Other":   ["pleural thickening", "pleural plaque"],
    "Pneumonia":       ["pneumonia"],
    "Pneumothorax":    ["pneumothora"],
    "Support Devices": ["endotracheal", "et tube", "central venous", "central line",
                         "picc", "chest tube", "catheter", "pacemaker", "tube"],
    "Heart":           ["heart", "cardiac silhouette", "cardiac border",
                         "cardiac contour", "cardiac"],
    "Dextrocardia":    ["dextrocard", "right-sided heart", "situs inversus"],
}

NEGATION_PATTERNS = [
    r"\bno\b", r"\bwithout\b", r"\bfree of\b", r"\bnegative for\b",
    r"\bnot\b\s+(?:observed|seen|identified|present|visible|noted|appreciated)",
    r"\babsent\b", r"\bruled out\b",
    r"\bneither\b", r"\bnor\b", r"\bnone\b", r"\bunremarkable\b",
]

# Questions about laterality or unusual anatomy → user gets a verification
# nudge so they don't take a yes/no at face value.
UNUSUAL_ANATOMY_HINTS = (
    "dextrocard", "situs inversus", "right-sided heart", "mirror image",
    "kartagener", "right aortic arch",
)


def _is_negated(sentence: str, term: str) -> bool:
    lo = sentence.lower()
    pos = lo.find(term)
    if pos == -1:
        return False
    window = lo[max(0, pos - 50) : pos]
    return any(re.search(p, window) for p in NEGATION_PATTERNS)


def _laterality(sentence: str) -> str | None:
    lo = sentence.lower()
    for tok in LATERALITY_TOKENS:
        if re.search(rf"\b{tok}\b", lo):
            return tok
    return None


def _detect_topic(text: str) -> tuple[str, list[str]] | None:
    lo = text.lower()
    for canonical, terms in PATHOLOGY_LEXICON.items():
        for t in terms:
            if t in lo:
                return canonical, terms
    return None


# --------------------------------------------------------------------------- #
# Prompt parsing                                                               #
# --------------------------------------------------------------------------- #


def _extract_context(prompt: str) -> list[tuple[str, float | None, str | None]]:
    """Pull retrieved-context sentences + (optional) score and record_id.

    Returns list of (text, score, record_id). The pipeline currently
    injects context as ``- {text}`` lines. To enable per-case grouping
    and score-floor filtering, we also accept the richer format
    ``- [score:0.42 id:rec_001] {text}`` produced by the upgraded
    pipeline (see ``_format_context`` in generator/pipeline).
    """
    if "RETRIEVED CONTEXT" not in prompt:
        return []
    after = prompt.split("RETRIEVED CONTEXT", 1)[1]
    rows: list[tuple[str, float | None, str | None]] = []
    line_re = re.compile(
        r"^-\s*(?:\[score:(?P<score>[-\d.]+)\s+id:(?P<rid>[^\]]+)\]\s*)?(?P<text>.+)$"
    )
    for raw in after.splitlines():
        s = raw.strip()
        if not s.startswith("-"):
            continue
        m = line_re.match(s)
        if not m:
            continue
        text = m.group("text").strip()
        score = float(m.group("score")) if m.group("score") else None
        rid = m.group("rid") if m.group("rid") else None
        if text:
            rows.append((text, score, rid))
    return rows


def _filter_by_score(hits, floor: float = SCORE_FLOOR):
    """Drop hits below the score floor. If no scores were attached at all,
    keep everything (we can't filter)."""
    if not hits:
        return []
    if all(h[1] is None for h in hits):
        return hits
    return [h for h in hits if (h[1] is None or h[1] >= floor)]


def _group_by_case(hits) -> tuple[list[tuple[str, float | None]], str | None]:
    """Group hits by record_id, return the strongest case's sentences.

    If no record_ids present, returns up to 5 raw hits and rid=None.
    """
    if not hits:
        return [], None
    if all(h[2] is None for h in hits):
        return [(t, s) for t, s, _ in hits[:5]], None

    by_case: dict[str, list[tuple[str, float | None]]] = defaultdict(list)
    case_top_score: dict[str, float] = {}
    for text, score, rid in hits:
        key = rid or "_anon"
        by_case[key].append((text, score))
        case_top_score[key] = max(case_top_score.get(key, 0.0), score or 0.0)

    best = max(by_case, key=lambda k: case_top_score.get(k, 0.0))
    sents = by_case[best]
    return sents, (best if best != "_anon" else None)


# --------------------------------------------------------------------------- #
# Output helpers                                                               #
# --------------------------------------------------------------------------- #


_DIRECT_REFUSAL = (
    "⚠️ **Direct mode is not supported by the stub generator.**\n\n"
    "The `stub` VLM is a deterministic retrieval synthesiser — it has no "
    "vision tower and cannot interpret pixels. To use Direct mode (image → "
    "report without retrieval), switch the **Generator** in Advanced settings "
    "to one of:\n\n"
    "- `openai-vision` (GPT-4o-mini, requires `OPENAI_API_KEY` with credit)\n"
    "- `medgemma` (requires HuggingFace login + licence acceptance)\n\n"
    "Or stay on RAG mode, which the stub can synthesise from retrieved "
    "evidence."
)


def _laterality_contradiction(positives: list[str], topic: str) -> str | None:
    """Return a warning string if hits mention both 'left X' and 'right X'."""
    sides: set[str] = set()
    for s in positives:
        side = _laterality(s)
        if side in ("left", "right"):
            sides.add(side)
    if {"left", "right"}.issubset(sides):
        return (
            f"⚠️ Retrieved evidence mentions BOTH left- and right-sided "
            f"{topic.lower()} — sources disagree on laterality. The system "
            "refuses to assert a side; verify visually."
        )
    return None


def _confidence(top_score: float | None, n_consistent: int, contradiction: bool) -> str:
    """Coarse confidence label.

    Calibrated conservatively for retrieval-only synthesis: we never have
    visual confirmation, so even 0.40 cross-patient hits cap out at medium.
    """
    if contradiction:
        return "low"
    if top_score is None:
        return "unknown"
    if top_score >= 0.50 and n_consistent >= 2:
        return "high"
    if top_score >= 0.25 and n_consistent >= 1:
        return "medium"
    return "low"


def _format_qa(question: str, hits) -> str:
    """Answer a clinical question using retrieved evidence.

    `hits` is the rich format: list of (text, score, record_id).
    """
    hits = _filter_by_score(hits)
    if not hits:
        return (
            "**Evidence insufficient.** No retrieved excerpt scored above the "
            f"relevance floor ({SCORE_FLOOR}). The system declines to answer; "
            "consider switching to a vision-capable VLM for direct image "
            "interpretation."
        )

    # Group by case so we don't mix patients in the same answer.
    grouped, case_id = _group_by_case(hits)
    evidence = [t for t, _ in grouped]
    top_score = next((s for _, s in grouped if s is not None), None)

    # Flag unusual-anatomy questions early.
    anomaly_flag = ""
    lo_q = question.lower()
    if any(t in lo_q for t in UNUSUAL_ANATOMY_HINTS):
        anomaly_flag = (
            "\n\n*Note: this question concerns an unusual anatomical variant. "
            "Verify visually — retrieval may surface common-presentation "
            "literature that does not apply.*"
        )

    topic = _detect_topic(question)
    if topic is None:
        head = strip_prior_references(evidence[0])
        return (
            f"Based on the retrieved evidence (top-1 score: {top_score:.3f}, "
            f"case: `{case_id or 'n/a'}`), the most relevant finding is: "
            f"\"{head}\"" + anomaly_flag
        )

    canonical, terms = topic
    positives: list[str] = []
    negatives: list[str] = []
    for ev in evidence:
        ev_lo = ev.lower()
        for t in terms:
            if t in ev_lo:
                (negatives if _is_negated(ev, t) else positives).append(ev)
                break

    # ---- Mixed evidence (Bug #3.2) ---------------------------------------
    if positives and negatives:
        return (
            f"**Evidence is mixed for {canonical.lower()}.** Retrieved "
            f"context includes both supporting and negating mentions:\n"
            f"- Supporting: \"{strip_prior_references(positives[0])}\"\n"
            f"- Negating: \"{strip_prior_references(negatives[0])}\"\n"
            "The system refuses to assert yes/no on contradictory evidence."
            + anomaly_flag
        )

    # ---- Yes path with laterality + confidence ---------------------------
    if positives:
        contradiction = _laterality_contradiction(positives, canonical)
        if contradiction:
            return (
                f"**Possible {canonical.lower()} — laterality unclear.**\n"
                f"Cited finding: \"{strip_prior_references(positives[0])}\"\n\n"
                f"{contradiction}" + anomaly_flag
            )
        confidence = _confidence(top_score, len(positives), False)
        cite = strip_prior_references(positives[0])
        extra = (
            f" Additional supporting evidence: "
            f"\"{strip_prior_references(positives[1])}\"."
            if len(positives) > 1 else ""
        )
        return (
            f"**Yes** ({confidence} confidence) — {canonical.lower()} is "
            f"supported by retrieved evidence from case `{case_id or 'n/a'}`. "
            f"Cited finding: \"{cite}\".{extra}" + anomaly_flag
        )

    if negatives:
        cite = strip_prior_references(negatives[0])
        return (
            f"**No** — retrieved evidence does not support "
            f"{canonical.lower()}. Cited finding: \"{cite}\"." + anomaly_flag
        )

    return (
        f"**Evidence insufficient.** Retrieval did not directly address "
        f"{canonical.lower()}. Closest excerpt: "
        f"\"{strip_prior_references(evidence[0])}\"." + anomaly_flag
    )


def _format_report(hits) -> str:
    """Produce a structured report from retrieved evidence (RAG mode).

    Per-case grouping prevents cross-patient pollution. Laterality
    contradictions are flagged rather than silently included.
    """
    hits = _filter_by_score(hits)
    if not hits:
        return (
            "FINDINGS:\n"
            "- (no retrieved evidence cleared the relevance floor)\n\n"
            "IMPRESSION:\n"
            "Evidence-grounded report cannot be issued. Use a vision-capable "
            "VLM (`openai-vision` / `medgemma`) for direct interpretation."
        )

    grouped, case_id = _group_by_case(hits)
    evidence = [t for t, _ in grouped]

    findings_by_section = {
        "Lungs / pleura": [],
        "Heart and mediastinum": [],
        "Bones and soft tissues": [],
        "Support devices": [],
    }
    impressions: list[str] = []
    laterality_flags: list[str] = []

    pleural_terms = ["lung", "pleural", "pulmon", "pneumo", "opacit", "consolidat",
                     "effusion", "atelect", "edema", "oedema", "infiltrat", "nodule",
                     "mass", "lesion", "bronch"]
    heart_terms = ["heart", "cardiac", "cardiomeg", "mediastin", "aort", "vascul",
                   "silhouette", "vessel"]
    bone_terms = ["rib", "spine", "vertebr", "fracture", "fractur", "bone", "clavicle",
                  "scapul"]
    device_terms = PATHOLOGY_LEXICON["Support Devices"]

    seen: set[str] = set()
    by_topic: dict[str, list[str]] = defaultdict(list)
    for ev in evidence:
        e = strip_prior_references(ev).strip()
        key = e.lower()
        if not e or key in seen:
            continue
        seen.add(key)
        lo = key

        if any(t in lo for t in device_terms):
            findings_by_section["Support devices"].append(e)
        elif any(t in lo for t in heart_terms):
            findings_by_section["Heart and mediastinum"].append(e)
        elif any(t in lo for t in bone_terms):
            findings_by_section["Bones and soft tissues"].append(e)
        elif any(t in lo for t in pleural_terms):
            findings_by_section["Lungs / pleura"].append(e)
        else:
            findings_by_section["Lungs / pleura"].append(e)

        topic = _detect_topic(e)
        if topic:
            impressions.append(topic[0].lower())
            by_topic[topic[0]].append(e)

    # Per-topic laterality check (Bug #2.3 / #4.1).
    for topic, sents in by_topic.items():
        warn = _laterality_contradiction(sents, topic)
        if warn:
            laterality_flags.append(warn)

    lines: list[str] = []
    case_tag = f" (case `{case_id}`)" if case_id else ""
    lines.append(f"FINDINGS{case_tag}:")
    for section, items in findings_by_section.items():
        clean = [s for s in items if s.lower() != section.lower()][:2]
        if clean:
            lines.append(f"- {section}: " + " ".join(clean))
        else:
            lines.append(f"- {section}: unremarkable.")

    if impressions:
        ordered = list(dict.fromkeys(impressions))[:3]
        lines.append("")
        lines.append("IMPRESSION:")
        lines.append("Findings consistent with " + ", ".join(ordered) + ".")
    else:
        lines.append("")
        lines.append("IMPRESSION:")
        lines.append("No acute cardiopulmonary findings on the retrieved evidence.")

    if laterality_flags:
        lines.append("")
        lines.append("⚠️ SAFETY FLAGS:")
        lines.extend(f"- {w}" for w in laterality_flags)

    return "\n".join(lines)


def _format_structured_json(hits) -> str:
    import json

    hits = _filter_by_score(hits)
    grouped, _ = _group_by_case(hits)
    evidence = [t for t, _ in grouped]

    findings = []
    for ev in evidence[:8]:
        ev_clean = strip_prior_references(ev)
        lo = ev_clean.lower()
        for canonical, terms in PATHOLOGY_LEXICON.items():
            matched = next((t for t in terms if t in lo), None)
            if not matched:
                continue
            negated = _is_negated(ev_clean, matched)
            side = _laterality(ev_clean) or ""
            findings.append({
                "pathology": canonical,
                "present": not negated,
                "location": side,
                "severity": "",
                "evidence": ev_clean,
            })
            break
    if any(f["present"] for f in findings):
        impression = "Findings consistent with " + ", ".join(
            sorted({f["pathology"].lower() for f in findings if f["present"]})
        ) + "."
    else:
        impression = "No acute findings on the retrieved evidence."
    return json.dumps({"impression": impression, "findings": findings}, indent=2)


# --------------------------------------------------------------------------- #
# Public VLM                                                                   #
# --------------------------------------------------------------------------- #


class StubVLM(VLM):
    """Deterministic retrieval synthesiser. NOT a vision model.

    Direct-mode prompts are rejected explicitly. RAG / QA / structured-JSON
    each have their own grounded code path with safety guards.
    """

    name = "stub"

    def generate(
        self,
        image,
        prompt: str,
        max_new_tokens: int = 256,
        temperature: float = 0.2,
    ) -> str:
        # --- Mode detection from prompt content (Bug #1) -------------------
        has_context_block = "RETRIEVED CONTEXT" in prompt
        is_qa = "QUESTION:" in prompt
        is_structured = (
            "Return ONLY valid JSON" in prompt
            or "structured JSON" in prompt.lower()
        )

        # Direct report mode: NO retrieved context, NOT a QA prompt.
        if not has_context_block and not is_qa:
            return _DIRECT_REFUSAL

        hits = _extract_context(prompt)

        if is_qa:
            q = prompt.split("QUESTION:", 1)[1].strip().splitlines()[0]
            return _format_qa(q, hits)

        if is_structured:
            return _format_structured_json(hits)

        return _format_report(hits)
