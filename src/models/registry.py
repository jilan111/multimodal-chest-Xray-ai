"""Lazy model registry — only imports / loads what is actually requested."""

from __future__ import annotations

from typing import Callable

from src.models.base import VisionRetriever, VLM
from src.utils.logging_utils import get_logger

log = get_logger(__name__)

_RETRIEVERS: dict[str, Callable[..., VisionRetriever]] = {}
_VLMS: dict[str, Callable[..., VLM]] = {}


def _register_retriever(name: str):
    def deco(fn):
        _RETRIEVERS[name] = fn
        return fn

    return deco


def _register_vlm(name: str):
    def deco(fn):
        _VLMS[name] = fn
        return fn

    return deco


@_register_retriever("colpali")
def _make_colpali(**kw) -> VisionRetriever:
    from src.models.colpali_wrapper import ColPaliRetriever

    return ColPaliRetriever(**kw)


@_register_retriever("clip")
def _make_clip(**kw) -> VisionRetriever:
    from src.models.clip_wrapper import CLIPRetriever

    return CLIPRetriever(**kw)


@_register_retriever("stub")
def _make_stub_retriever(**kw) -> VisionRetriever:
    from src.models.stub_models import StubRetriever

    return StubRetriever()


@_register_vlm("medgemma")
def _make_medgemma(**kw) -> VLM:
    from src.models.medgemma_wrapper import MedGemmaVLM

    return MedGemmaVLM(**kw)


@_register_vlm("openai-vision")
def _make_openai_vlm(**kw) -> VLM:
    from src.models.openai_vlm import OpenAIVisionVLM

    return OpenAIVisionVLM(**kw)


@_register_vlm("stub")
def _make_stub_vlm(**kw) -> VLM:
    from src.models.stub_models import StubVLM

    return StubVLM()


def list_retrievers() -> list[str]:
    return list(_RETRIEVERS)


def list_vlms() -> list[str]:
    return list(_VLMS)


def get_retriever(name: str, **kw) -> VisionRetriever:
    if name not in _RETRIEVERS:
        raise KeyError(
            f"Unknown retriever '{name}'. Available: {list_retrievers()}"
        )
    return _RETRIEVERS[name](**kw)


def get_vlm(name: str, **kw) -> VLM:
    if name not in _VLMS:
        raise KeyError(f"Unknown VLM '{name}'. Available: {list_vlms()}")
    return _VLMS[name](**kw)
