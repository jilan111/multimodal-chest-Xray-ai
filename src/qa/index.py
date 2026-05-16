"""FAISS-backed retrieval index over the report/sentence corpus.

We support two corpus modes:
- ``image``: index image embeddings. Query with an image OR a description.
- ``sentence``: index sentence embeddings (used by CXR-RePaiR-Gen). Query
  with image OR text.

A small JSON sidecar stores the corpus metadata (record_id, report,
image_path, sentence) so retrieval results are self-contained.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
from PIL import Image
from tqdm import tqdm

from src.models.base import VisionRetriever
from src.utils.config import PATHS, RETRIEVAL
from src.utils.logging_utils import get_logger
from src.utils.text import split_sentences, strip_prior_references

log = get_logger(__name__)


@dataclass
class RetrievalHit:
    score: float
    record_id: str
    image_path: str | None
    text: str
    extra: dict | None = None

    def to_dict(self) -> dict:
        return {
            "score": float(self.score),
            "record_id": self.record_id,
            "image_path": self.image_path,
            "text": self.text,
            "extra": self.extra or {},
        }


class FaissIndex:
    def __init__(self, dim: int):
        import faiss

        self.faiss = faiss
        # Inner product on L2-normalised vectors == cosine similarity.
        self.index = faiss.IndexFlatIP(dim)
        self.metadata: list[dict] = []
        self.dim = dim

    def add(self, embeddings: np.ndarray, metadata: list[dict]) -> None:
        assert embeddings.shape[0] == len(metadata)
        if embeddings.dtype != np.float32:
            embeddings = embeddings.astype(np.float32)
        self.index.add(embeddings)
        self.metadata.extend(metadata)

    def search(self, query: np.ndarray, k: int) -> list[RetrievalHit]:
        if query.ndim == 1:
            query = query[None, :]
        if query.dtype != np.float32:
            query = query.astype(np.float32)
        scores, ids = self.index.search(query, k)
        hits: list[RetrievalHit] = []
        for s, i in zip(scores[0], ids[0]):
            if i == -1:
                continue
            meta = self.metadata[i]
            hits.append(
                RetrievalHit(
                    score=float(s),
                    record_id=meta.get("record_id", ""),
                    image_path=meta.get("image_path"),
                    text=meta.get("text", ""),
                    extra=meta.get("extra"),
                )
            )
        return hits

    # --- Persistence ------------------------------------------------------

    def save(self, dir_path: Path | str) -> None:
        dir_path = Path(dir_path)
        dir_path.mkdir(parents=True, exist_ok=True)
        self.faiss.write_index(self.index, str(dir_path / "index.faiss"))
        (dir_path / "metadata.jsonl").write_text(
            "\n".join(json.dumps(m) for m in self.metadata)
        )
        (dir_path / "config.json").write_text(json.dumps({"dim": self.dim}))
        log.info("Saved index (%d vectors) to %s", len(self.metadata), dir_path)

    @classmethod
    def load(cls, dir_path: Path | str) -> "FaissIndex":
        import faiss

        dir_path = Path(dir_path)
        cfg = json.loads((dir_path / "config.json").read_text())
        obj = cls.__new__(cls)
        obj.faiss = faiss
        obj.dim = cfg["dim"]
        obj.index = faiss.read_index(str(dir_path / "index.faiss"))
        obj.metadata = [
            json.loads(line)
            for line in (dir_path / "metadata.jsonl").read_text().splitlines()
            if line.strip()
        ]
        return obj


# --- Builders ---------------------------------------------------------------


def build_image_index(
    df: pd.DataFrame,
    retriever: VisionRetriever,
    *,
    batch_size: int = 8,
    out_dir: Path | str | None = None,
) -> FaissIndex:
    """Index one embedding per study, using its primary image."""
    images: list[Image.Image] = []
    meta: list[dict] = []
    for row in tqdm(df.itertuples(index=False), total=len(df), desc="Loading images"):
        path = getattr(row, "image_path", "")
        if not path:
            continue
        try:
            img = Image.open(path).convert("RGB")
        except (FileNotFoundError, OSError):
            log.debug("Skipping unreadable image: %s", path)
            continue
        images.append(img)
        meta.append(
            {
                "record_id": str(row.record_id),
                "image_path": path,
                "text": strip_prior_references(row.report),
            }
        )

    if not images:
        raise RuntimeError(
            "No images could be loaded. Check that data/raw/ contains the "
            "image files referenced in the CSV."
        )

    log.info("Encoding %d images with %s", len(images), retriever.name)
    embs = []
    for i in range(0, len(images), batch_size):
        embs.append(retriever.encode_image(images[i : i + batch_size]))
    emb = np.concatenate(embs, axis=0).astype(np.float32)

    idx = FaissIndex(emb.shape[1])
    idx.add(emb, meta)
    if out_dir:
        idx.save(out_dir)
    return idx


def build_sentence_index(
    df: pd.DataFrame,
    retriever: VisionRetriever,
    *,
    out_dir: Path | str | None = None,
) -> FaissIndex:
    """Index one embedding per sentence in the report corpus.

    Mirrors CXR-RePaiR-Gen's sentence-level retrieval strategy, which
    they showed produces more concise, targeted prompts than report-level
    indexing.
    """
    sentences: list[str] = []
    meta: list[dict] = []
    for row in df.itertuples(index=False):
        clean = strip_prior_references(row.report)
        for sent in split_sentences(clean):
            sentences.append(sent)
            meta.append(
                {
                    "record_id": str(row.record_id),
                    "image_path": getattr(row, "image_path", ""),
                    "text": sent,
                }
            )

    log.info("Encoding %d sentences with %s", len(sentences), retriever.name)
    emb = retriever.encode_text(sentences).astype(np.float32)
    idx = FaissIndex(emb.shape[1])
    idx.add(emb, meta)
    if out_dir:
        idx.save(out_dir)
    return idx


def load_index(dir_path: Path | str | None = None) -> FaissIndex:
    return FaissIndex.load(dir_path or PATHS.index_dir)
