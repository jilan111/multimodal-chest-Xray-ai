"""Report-generation pipeline.

Two modes:

* ``direct``  — feed the image straight to MedGemma. This isolates the
  VLM's own visual reasoning ability.

* ``rag``     — retrieve the top-K most similar studies (ColPali or CLIP),
  use their report sentences as evidence, then ask MedGemma to write a
  grounded report. This follows CXR-RePaiR-Gen's recipe but with an open
  multimodal LLM instead of OpenAI GPT.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from PIL import Image

from src.models.base import VLM, VisionRetriever
from src.qa.index import FaissIndex, RetrievalHit
from src.report_generation.prompts import (
    REPORT_PROMPT_DIRECT,
    REPORT_PROMPT_RAG,
    STRUCTURED_JSON_PROMPT,
)
from src.utils.audit import check_laterality_contradiction, hits_to_audit, write_audit
from src.utils.config import MODELS, RETRIEVAL
from src.utils.logging_utils import get_logger
from src.utils.text import strip_prior_references

log = get_logger(__name__)


@dataclass
class ReportResult:
    text: str
    mode: str  # "direct" | "rag"
    model: str
    retrieved: list[RetrievalHit]
    structured: dict | None = None

    def to_dict(self) -> dict:
        return {
            "text": self.text,
            "mode": self.mode,
            "model": self.model,
            "retrieved": [h.to_dict() for h in self.retrieved],
            "structured": self.structured,
        }


class ReportGenerator:
    def __init__(
        self,
        vlm: VLM,
        *,
        retriever: VisionRetriever | None = None,
        index: FaissIndex | None = None,
        top_k: int = RETRIEVAL.top_k,
    ) -> None:
        if (retriever is None) ^ (index is None):
            raise ValueError("retriever and index must be set together (RAG mode)")
        self.vlm = vlm
        self.retriever = retriever
        self.index = index
        self.top_k = top_k

    # -- Helpers -----------------------------------------------------------

    def _retrieve(self, image: Image.Image) -> list[RetrievalHit]:
        if self.retriever is None or self.index is None:
            return []
        q_emb = self.retriever.encode_image([image])
        return self.index.search(q_emb[0], k=self.top_k)

    @staticmethod
    def _format_context(hits: list[RetrievalHit]) -> str:
        """Emit retrieved hits as ``- [score:S id:R] text`` lines.

        The score + record_id metadata lets downstream consumers (e.g.
        ``StubVLM``) group hits by case and apply a relevance floor —
        the fixes for Bug #2 (cross-patient pollution) and #3.3 (weak
        retrieval should not produce a confident answer).
        """
        if not hits:
            return "(none)"
        seen: set[str] = set()
        lines: list[str] = []
        for h in hits:
            t = strip_prior_references(h.text).strip()
            key = t.lower()
            if not t or key in seen:
                continue
            seen.add(key)
            rid = h.record_id or "unknown"
            lines.append(f"- [score:{h.score:.3f} id:{rid}] {t}")
        return "\n".join(lines)

    # -- Public API --------------------------------------------------------

    def generate(
        self,
        image_path: str | Path,
        *,
        mode: Literal["direct", "rag", "structured"] = "rag",
        max_new_tokens: int = MODELS.max_new_tokens,
        temperature: float = MODELS.temperature,
    ) -> ReportResult:
        image = Image.open(image_path).convert("RGB")
        hits = self._retrieve(image) if mode in {"rag", "structured"} else []

        if mode == "direct":
            prompt = REPORT_PROMPT_DIRECT
        elif mode == "rag":
            prompt = REPORT_PROMPT_RAG.format(context=self._format_context(hits))
        else:  # structured
            prompt = STRUCTURED_JSON_PROMPT.format(context=self._format_context(hits))

        text = self.vlm.generate(
            image, prompt, max_new_tokens=max_new_tokens, temperature=temperature
        )
        text = strip_prior_references(text)

        # Safety guard (Bug #4.1): last-line-of-defense left/right check.
        # Catches contradictions that slip past the synthesiser, e.g. when a
        # real VLM produces output that mentions both sides of the same
        # pathology.
        contradiction = check_laterality_contradiction(text)
        if contradiction and "⚠️" not in text:
            text += f"\n\n⚠️ SAFETY FLAG: {contradiction}"

        structured = None
        if mode == "structured":
            structured = self._safe_json(text)

        # Audit log (Bug #4.2) — append-only record for review.
        write_audit({
            "kind": "report",
            "mode": mode,
            "model": self.vlm.name,
            "retriever": self.retriever.name if self.retriever else None,
            "image_path": str(image_path),
            "n_retrieved": len(hits),
            "retrieved": hits_to_audit(hits),
            "contradiction": contradiction,
            "output_preview": text[:400],
        })

        return ReportResult(
            text=text,
            mode=mode,
            model=self.vlm.name,
            retrieved=hits,
            structured=structured,
        )

    @staticmethod
    def _safe_json(text: str) -> dict | None:
        """Find the first JSON object in the model output."""
        start = text.find("{")
        end = text.rfind("}")
        if start == -1 or end == -1 or end <= start:
            return None
        try:
            return json.loads(text[start : end + 1])
        except json.JSONDecodeError:
            return None
