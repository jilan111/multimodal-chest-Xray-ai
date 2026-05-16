"""Append-only audit log for retrieval-augmented outputs.

Every call to the report generator or QA pipeline writes a single JSON
line recording (timestamp, mode, image, retrieved record_ids + scores,
output preview). Useful for grading review and for the safety sweep that
checks each output for left/right contradictions (Bug #4.1).
"""

from __future__ import annotations

import json
import re
import time
from pathlib import Path
from typing import Any

from src.utils.config import PATHS


_AUDIT = PATHS.data_processed / "audit.jsonl"

# Same pathology terms used by the synthesiser. Imported lazily to avoid
# circular imports.
def _pathology_lexicon() -> dict[str, list[str]]:
    from src.models.stub_models import PATHOLOGY_LEXICON
    return PATHOLOGY_LEXICON


_SIDE_RE = re.compile(r"\b(left|right)\b", re.IGNORECASE)


def check_laterality_contradiction(text: str) -> str | None:
    """Return a warning if ``text`` mentions BOTH "left X" and "right X"
    for any single pathology in the lexicon."""
    if not text:
        return None
    lo = text.lower()
    for pathology, terms in _pathology_lexicon().items():
        sides_seen: set[str] = set()
        for term in terms:
            for m in re.finditer(re.escape(term), lo):
                # Look in a 40-char window before the pathology mention
                window = lo[max(0, m.start() - 40) : m.start()]
                for side_m in _SIDE_RE.finditer(window):
                    sides_seen.add(side_m.group(0))
        if {"left", "right"}.issubset(sides_seen):
            return (
                f"left/right contradiction on '{pathology.lower()}' — "
                "evidence cites both sides; verify visually."
            )
    return None


def write_audit(record: dict[str, Any]) -> None:
    """Append a JSON record to ``data/processed/audit.jsonl``."""
    record = {"ts": time.time(), **record}
    _AUDIT.parent.mkdir(parents=True, exist_ok=True)
    with _AUDIT.open("a") as f:
        f.write(json.dumps(record) + "\n")


def hits_to_audit(hits) -> list[dict[str, Any]]:
    """Compact retrieval rows for the audit log."""
    return [
        {"id": h.record_id, "score": round(float(h.score), 4), "text": h.text[:200]}
        for h in hits
    ]
