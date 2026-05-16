"""CLIP wrapper for the suggested baseline.

Standard OpenAI CLIP isn't trained on medical text, so we expect it to
underperform ColPali on this task. We keep it lightweight (ViT-B/32)
so the comparison runs on CPU.
"""

from __future__ import annotations

import numpy as np
from PIL import Image

from src.models.base import VisionRetriever
from src.utils.config import MODELS, resolve_device
from src.utils.logging_utils import get_logger

log = get_logger(__name__)


class CLIPRetriever(VisionRetriever):
    name = "clip"

    def __init__(self, model_id: str | None = None, device: str | None = None) -> None:
        from transformers import CLIPModel, CLIPProcessor

        self.model_id = model_id or MODELS.clip_id
        self.device = resolve_device(device)
        log.info("Loading CLIP (%s) on %s", self.model_id, self.device)
        self.model = CLIPModel.from_pretrained(self.model_id).to(self.device).eval()
        self.processor = CLIPProcessor.from_pretrained(self.model_id)
        import torch

        self.torch = torch

    def _to_tensor(self, out) -> "torch.Tensor":
        """transformers v5 sometimes returns ModelOutput where v4 returned Tensor.
        Unwrap to the projected joint-embedding tensor either way."""
        if isinstance(out, self.torch.Tensor):
            return out
        for attr in ("image_embeds", "text_embeds", "pooler_output"):
            if hasattr(out, attr):
                t = getattr(out, attr)
                if t is not None:
                    return t
        if hasattr(out, "last_hidden_state"):
            return out.last_hidden_state.mean(dim=1)
        raise TypeError(f"Unexpected CLIP output: {type(out).__name__}")

    def _normalize(self, t) -> np.ndarray:
        t = self._to_tensor(t)
        t = self.torch.nn.functional.normalize(t, dim=-1)
        return t.detach().cpu().to(self.torch.float32).numpy().astype(np.float32)

    def encode_image(self, images: list[Image.Image]) -> np.ndarray:
        inputs = self.processor(images=images, return_tensors="pt").to(self.device)
        with self.torch.no_grad():
            feats = self.model.get_image_features(**inputs)
        return self._normalize(feats)

    def encode_text(self, texts: list[str]) -> np.ndarray:
        inputs = self.processor(
            text=texts, return_tensors="pt", padding=True, truncation=True
        ).to(self.device)
        with self.torch.no_grad():
            feats = self.model.get_text_features(**inputs)
        return self._normalize(feats)

    def dim(self) -> int:
        return int(self.model.config.projection_dim)
