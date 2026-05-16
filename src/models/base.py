"""Shared interfaces for the multimodal models used in this project."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image


@dataclass
class ImageInput:
    image_path: str | Path
    record_id: str | None = None

    def open(self) -> Image.Image:
        return Image.open(self.image_path).convert("RGB")


class VisionRetriever(ABC):
    """A model that produces dense embeddings used for similarity search."""

    name: str

    @abstractmethod
    def encode_image(self, images: list[Image.Image]) -> np.ndarray:
        """Return (N, D) float32 array of L2-normalised image embeddings."""

    @abstractmethod
    def encode_text(self, texts: list[str]) -> np.ndarray:
        """Return (N, D) float32 array of L2-normalised text embeddings."""

    def dim(self) -> int:
        raise NotImplementedError


class VLM(ABC):
    """A vision-language generator (image + prompt -> text)."""

    name: str

    @abstractmethod
    def generate(
        self,
        image: Image.Image | None,
        prompt: str,
        max_new_tokens: int = 256,
        temperature: float = 0.2,
    ) -> str:
        ...
