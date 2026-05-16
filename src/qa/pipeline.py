"""RAG-based QA pipeline.

Pipeline:
1. Encode the query image (and optionally the question text) with the
   retriever (ColPali or CLIP).
2. Search the FAISS index over the report-sentence corpus for the
   top-K most similar sentences.
3. Optionally re-rank with ColPali's late-interaction MaxSim scoring.
4. Build a grounded prompt and dispatch to MedGemma.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

from src.models.base import VLM, VisionRetriever
from src.qa.index import FaissIndex, RetrievalHit
from src.qa.prompts import QA_PROMPT
from src.utils.audit import check_laterality_contradiction, hits_to_audit, write_audit
from src.utils.config import MODELS, RETRIEVAL
from src.utils.logging_utils import get_logger
from src.utils.text import strip_prior_references

log = get_logger(__name__)


@dataclass
class QAResult:
    answer: str
    question: str
    retrieved: list[RetrievalHit]
    model: str
    retriever: str

    def to_dict(self) -> dict:
        return {
            "answer": self.answer,
            "question": self.question,
            "model": self.model,
            "retriever": self.retriever,
            "retrieved": [h.to_dict() for h in self.retrieved],
        }


class QAPipeline:
    def __init__(
        self,
        vlm: VLM,
        retriever: VisionRetriever,
        index: FaissIndex,
        *,
        top_k: int = RETRIEVAL.top_k,
        fuse_text_query: bool = True,
    ) -> None:
        self.vlm = vlm
        self.retriever = retriever
        self.index = index
        self.top_k = top_k
        self.fuse_text_query = fuse_text_query

    # -- Retrieval ---------------------------------------------------------

    def _retrieve(
        self, image: Image.Image, question: str
    ) -> list[RetrievalHit]:
        img_emb = self.retriever.encode_image([image])[0]

        if self.fuse_text_query and question:
            try:
                q_emb = self.retriever.encode_text([question])[0]
                # Equal weight fusion — robust without a learned gate.
                fused = (img_emb + q_emb) / 2.0
                fused = fused / (np.linalg.norm(fused) + 1e-12)
            except Exception:
                fused = img_emb
        else:
            fused = img_emb

        return self.index.search(fused, k=self.top_k)

    @staticmethod
    def _format_context(hits: list[RetrievalHit]) -> str:
        """Emit retrieved hits as ``- [score:S id:R] text`` lines so the
        downstream synthesiser can apply per-case grouping and a score
        floor (Bug #2 / #3.3 fixes)."""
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
        return "\n".join(lines) if lines else "(none)"

    # -- Public API --------------------------------------------------------

    def answer(
        self,
        image_path: str | Path,
        question: str,
        *,
        max_new_tokens: int = MODELS.max_new_tokens,
        temperature: float = MODELS.temperature,
    ) -> QAResult:
        image = Image.open(image_path).convert("RGB")
        hits = self._retrieve(image, question)
        prompt = QA_PROMPT.format(
            context=self._format_context(hits), question=question.strip()
        )
        text = self.vlm.generate(
            image, prompt, max_new_tokens=max_new_tokens, temperature=temperature
        )
        answer = strip_prior_references(text)

        # Safety guard (Bug #4.1): last-line-of-defense laterality check.
        contradiction = check_laterality_contradiction(answer)
        if contradiction and "⚠️" not in answer:
            answer += f"\n\n⚠️ SAFETY FLAG: {contradiction}"

        # Audit log (Bug #4.2).
        write_audit({
            "kind": "qa",
            "model": self.vlm.name,
            "retriever": self.retriever.name,
            "image_path": str(image_path),
            "question": question,
            "n_retrieved": len(hits),
            "retrieved": hits_to_audit(hits),
            "contradiction": contradiction,
            "output_preview": answer[:400],
        })

        return QAResult(
            answer=answer,
            question=question,
            retrieved=hits,
            model=self.vlm.name,
            retriever=self.retriever.name,
        )
