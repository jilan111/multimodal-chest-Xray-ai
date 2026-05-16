"""OpenAI multimodal VLM wrapper (GPT-4o / GPT-4o-mini / GPT-4.1).

Reads ``OPENAI_API_KEY`` from the environment (or ``.env``) — never
hardcoded. Use this when you want real image-grounded generation
without downloading multi-GB local weights.

Model selection: defaults to ``gpt-4o-mini`` because it's fast,
cheap, and has a strong vision tower. Override with
``OPENAI_VLM_MODEL=gpt-4o`` for the full model.
"""

from __future__ import annotations

import base64
import io
import os
from pathlib import Path
from typing import Iterable

from PIL import Image

from src.models.base import VLM
from src.utils.logging_utils import get_logger

log = get_logger(__name__)


def _load_env_once() -> None:
    """Best-effort .env loader so the key works without explicit export."""
    if "_dotenv_loaded" in os.environ:
        return
    env_path = Path(__file__).resolve().parents[2] / ".env"
    if env_path.exists():
        for line in env_path.read_text().splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))
    os.environ["_dotenv_loaded"] = "1"


def _image_to_data_url(image: Image.Image, max_side: int = 768, fmt: str = "JPEG") -> str:
    """Downscale + base64-encode an image for the OpenAI vision API."""
    img = image.convert("RGB")
    w, h = img.size
    if max(w, h) > max_side:
        scale = max_side / max(w, h)
        img = img.resize((int(w * scale), int(h * scale)), Image.LANCZOS)
    buf = io.BytesIO()
    img.save(buf, format=fmt, quality=85)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    mime = "image/jpeg" if fmt.upper() == "JPEG" else "image/png"
    return f"data:{mime};base64,{b64}"


class OpenAIVisionVLM(VLM):
    """Image + prompt → text using OpenAI's chat completions vision API."""

    name = "openai-vision"

    def __init__(
        self,
        model: str | None = None,
        max_image_side: int = 768,
        timeout: float = 60.0,
    ) -> None:
        _load_env_once()

        if not os.environ.get("OPENAI_API_KEY"):
            raise OSError(
                "OPENAI_API_KEY is not set. Add it to .env (see .env.example) "
                "or `export OPENAI_API_KEY=...` before launching the app."
            )
        try:
            from openai import OpenAI  # type: ignore
        except ImportError as e:  # pragma: no cover
            raise ImportError(
                "openai package not installed. `pip install openai`."
            ) from e

        self.model = model or os.environ.get("OPENAI_VLM_MODEL", "gpt-4o-mini")
        self.max_image_side = max_image_side
        self.client = OpenAI(timeout=timeout)
        log.info("OpenAI VLM ready: model=%s", self.model)

    def generate(
        self,
        image: Image.Image | None,
        prompt: str,
        max_new_tokens: int = 384,
        temperature: float = 0.2,
    ) -> str:
        content: list[dict] = []
        if image is not None:
            content.append(
                {
                    "type": "image_url",
                    "image_url": {"url": _image_to_data_url(image, self.max_image_side)},
                }
            )
        content.append({"type": "text", "text": prompt})

        system = (
            "You are a senior radiologist. Use ONLY the visible findings on "
            "the provided chest radiograph plus the supplied retrieved "
            "evidence. Never reference prior studies or follow-up actions. "
            "Be concise, objective, and explicit when evidence is "
            "insufficient. If the image is not a chest radiograph, say so."
        )

        try:
            resp = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": system},
                    {"role": "user", "content": content},
                ],
                temperature=max(temperature, 1e-4),
                max_tokens=max_new_tokens,
            )
            return resp.choices[0].message.content.strip()
        except Exception as e:
            log.exception("OpenAI VLM call failed")
            return (
                f"[OpenAI VLM error: {type(e).__name__}: {e}]\n"
                "Fall back to the `stub` generator in Advanced settings."
            )
