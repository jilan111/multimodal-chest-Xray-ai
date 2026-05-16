"""Central configuration for the Chest X-Ray Intelligence System.

All paths and model IDs live here so the rest of the codebase stays
decoupled from filesystem layout and HuggingFace identifiers.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


@dataclass
class Paths:
    root: Path = ROOT
    data_raw: Path = ROOT / "data" / "raw"
    data_processed: Path = ROOT / "data" / "processed"
    index_dir: Path = ROOT / "data" / "index"
    cache_dir: Path = ROOT / "models_cache"

    # Outputs
    qa_dataset: Path = ROOT / "data" / "processed" / "qa_dataset.jsonl"
    reports_corpus: Path = ROOT / "data" / "processed" / "reports_corpus.parquet"
    eval_results: Path = ROOT / "data" / "processed" / "eval_results.json"


@dataclass
class ModelConfig:
    # MedGemma — Google's medical multimodal model
    medgemma_id: str = "google/medgemma-4b-it"

    # ColPali — visual document retrieval
    colpali_id: str = "vidore/colpali-v1.2"

    # CLIP — generic baseline (suggested in the brief)
    clip_id: str = "openai/clip-vit-base-patch32"

    # Device — set to "cuda", "mps", or "cpu"
    device: str = field(
        default_factory=lambda: os.environ.get("DEVICE", "auto")
    )

    # Generation defaults
    max_new_tokens: int = 256
    temperature: float = 0.2

    # Quantization (only valid on CUDA)
    load_in_4bit: bool = field(
        default_factory=lambda: os.environ.get("LOAD_IN_4BIT", "0") == "1"
    )


@dataclass
class RetrievalConfig:
    top_k: int = 5
    # Per-image patch embeddings from ColPali are aggregated to a single
    # vector via mean-pooling for FAISS storage.
    pool_strategy: str = "mean"
    similarity: str = "cosine"


PATHS = Paths()
MODELS = ModelConfig()
RETRIEVAL = RetrievalConfig()


def resolve_device(pref: str | None = None) -> str:
    """Resolve a torch device string, honoring the user preference."""
    import torch

    p = (pref or MODELS.device or "auto").lower()
    if p in {"cuda", "mps", "cpu"}:
        return p
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"
