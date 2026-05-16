"""Text post-processing helpers used by both modes."""

from __future__ import annotations

import re

# Phrases that pure retrieval pulls in but are noisy for a standalone study.
# Drawn from CXR-RePaiR-Gen — these reference priors or follow-up workflows
# that don't make sense without longitudinal context.
NOISE_PATTERNS = [
    r"\bcompared to (the )?(prior|previous).*?(study|exam|radiograph)s?\b",
    r"\bas (previously|prior(ly)?) (noted|seen|described)\b",
    r"\bsince the prior (study|exam|radiograph)s?\b",
    r"\bunchanged from (the )?prior\b",
    r"\bfollow[- ]?up( (radiographs?|imaging|exam|study))?( (are|is|may be))? recommended\b",
    r"\b(Dr\.|doctor)\s+[A-Z][a-z]+\b",
]


def strip_prior_references(text: str) -> str:
    """Remove sentences mentioning prior studies or follow-up directives."""
    if not text:
        return text
    out = text
    for pat in NOISE_PATTERNS:
        out = re.sub(pat, "", out, flags=re.IGNORECASE)
    # Collapse whitespace and dangling punctuation introduced by removal.
    out = re.sub(r"\s+([.,;])", r"\1", out)
    out = re.sub(r"\s{2,}", " ", out).strip()
    out = re.sub(r"(^|[.\s])(\.|,|;)+", r"\1", out).strip()
    return out


def split_sentences(text: str) -> list[str]:
    """Cheap sentence splitter — good enough for radiology impressions."""
    if not text:
        return []
    parts = re.split(r"(?<=[.!?])\s+", text.strip())
    return [p.strip() for p in parts if p.strip()]


def truncate_words(text: str, max_words: int = 120) -> str:
    words = text.split()
    if len(words) <= max_words:
        return text
    return " ".join(words[:max_words]).rstrip(",;:") + "..."
