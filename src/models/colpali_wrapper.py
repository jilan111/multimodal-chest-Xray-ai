"""ColPali wrapper for multimodal retrieval over chest X-rays.

ColPali (Faysse et al., 2024) was built for visual document retrieval —
each page produces ~1024 patch embeddings, and similarity is the MaxSim
between query token embeddings and patch embeddings.

For our system we use it to retrieve the most clinically similar
radiograph for a given image or text query. Patch embeddings are
mean-pooled into a single vector for FAISS storage, which sacrifices
some of the late-interaction precision in exchange for fast nearest-
neighbour search. Native MaxSim scoring is available via
``score_pairs`` when re-ranking a candidate set.
"""

from __future__ import annotations

from typing import Iterable

import numpy as np
from PIL import Image

from src.models.base import VisionRetriever
from src.utils.config import MODELS, resolve_device
from src.utils.logging_utils import get_logger

log = get_logger(__name__)


class ColPaliRetriever(VisionRetriever):
    name = "colpali"

    def __init__(
        self,
        model_id: str | None = None,
        device: str | None = None,
        batch_size: int = 4,
    ) -> None:
        import torch

        self.model_id = model_id or MODELS.colpali_id
        self.device = resolve_device(device)
        self.batch_size = batch_size
        self.torch = torch

        try:
            from colpali_engine.models import ColPali, ColPaliProcessor  # type: ignore
        except ImportError as e:  # pragma: no cover
            raise ImportError(
                "colpali-engine is required. Install via `pip install colpali-engine`."
            ) from e

        dtype = torch.bfloat16 if self.device == "cuda" else torch.float32

        log.info("Loading ColPali (%s) on %s", self.model_id, self.device)
        self.model = ColPali.from_pretrained(
            self.model_id, torch_dtype=dtype, device_map=self.device
        ).eval()
        self.processor = ColPaliProcessor.from_pretrained(self.model_id)
        self._dim: int | None = None

    # --- Encoding ----------------------------------------------------------

    def _pool(self, patch_embeddings: "torch.Tensor") -> np.ndarray:
        """Mean-pool patch embeddings -> single vector per image/query."""
        # shape: (batch, n_tokens, d)
        pooled = patch_embeddings.mean(dim=1)
        pooled = self.torch.nn.functional.normalize(pooled, dim=-1)
        return pooled.detach().cpu().to(self.torch.float32).numpy()

    def encode_image(self, images: list[Image.Image]) -> np.ndarray:
        out = []
        for i in range(0, len(images), self.batch_size):
            batch = images[i : i + self.batch_size]
            inputs = self.processor.process_images(batch).to(self.device)
            with self.torch.no_grad():
                emb = self.model(**inputs)  # (B, T, D)
            out.append(self._pool(emb))
        arr = np.concatenate(out, axis=0).astype(np.float32)
        self._dim = arr.shape[1]
        return arr

    def encode_text(self, texts: list[str]) -> np.ndarray:
        out = []
        for i in range(0, len(texts), self.batch_size):
            batch = texts[i : i + self.batch_size]
            inputs = self.processor.process_queries(batch).to(self.device)
            with self.torch.no_grad():
                emb = self.model(**inputs)  # (B, T, D)
            out.append(self._pool(emb))
        arr = np.concatenate(out, axis=0).astype(np.float32)
        self._dim = arr.shape[1]
        return arr

    def dim(self) -> int:
        if self._dim is None:
            # Run a tiny probe so callers can size the FAISS index up-front
            self.encode_text(["probe"])
        return self._dim  # type: ignore[return-value]

    # --- Late-interaction scoring -----------------------------------------

    def score_pairs(
        self, query_texts: list[str], images: list[Image.Image]
    ) -> np.ndarray:
        """Native ColPali MaxSim scoring for a small candidate set.

        Returns (Q, N) similarity matrix. Use this for re-ranking after
        coarse FAISS retrieval to recover ColPali's late-interaction quality.
        """
        q_inputs = self.processor.process_queries(query_texts).to(self.device)
        i_inputs = self.processor.process_images(images).to(self.device)
        with self.torch.no_grad():
            q_emb = self.model(**q_inputs)
            i_emb = self.model(**i_inputs)
            scores = self.processor.score_multi_vector(q_emb, i_emb)
        return scores.detach().cpu().to(self.torch.float32).numpy()
