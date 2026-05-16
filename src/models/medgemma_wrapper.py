"""MedGemma wrapper.

Google's MedGemma is a Gemma-derived multimodal model fine-tuned on
medical imagery (including chest X-rays). It accepts a PIL image plus a
text prompt and produces free-form text — perfect for both report
generation and grounded QA.

The HuggingFace model id (``google/medgemma-4b-it``) is gated; users
must accept the licence and authenticate (``huggingface-cli login``)
before first use.
"""

from __future__ import annotations

from typing import Iterable

from PIL import Image

from src.models.base import VLM
from src.utils.config import MODELS, resolve_device
from src.utils.logging_utils import get_logger

log = get_logger(__name__)


class MedGemmaVLM(VLM):
    name = "medgemma"

    def __init__(
        self,
        model_id: str | None = None,
        device: str | None = None,
        load_in_4bit: bool | None = None,
    ) -> None:
        import torch
        from transformers import AutoProcessor, AutoModelForImageTextToText

        self.model_id = model_id or MODELS.medgemma_id
        self.device = resolve_device(device)
        self.torch = torch

        kwargs = {}
        if (load_in_4bit if load_in_4bit is not None else MODELS.load_in_4bit) and self.device == "cuda":
            from transformers import BitsAndBytesConfig

            kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.bfloat16,
            )
        else:
            kwargs["torch_dtype"] = (
                torch.bfloat16 if self.device == "cuda" else torch.float32
            )

        log.info("Loading MedGemma (%s) on %s", self.model_id, self.device)
        self.processor = AutoProcessor.from_pretrained(self.model_id)
        self.model = AutoModelForImageTextToText.from_pretrained(
            self.model_id, device_map=self.device, **kwargs
        ).eval()

    def _messages(self, image: Image.Image | None, prompt: str) -> list[dict]:
        content: list[dict] = []
        if image is not None:
            content.append({"type": "image", "image": image})
        content.append({"type": "text", "text": prompt})
        return [
            {
                "role": "system",
                "content": [
                    {
                        "type": "text",
                        "text": (
                            "You are a senior radiologist. Answer using only the "
                            "evidence visible in the provided chest radiograph "
                            "and the supplied retrieved context. Be concise, "
                            "objective, and avoid referencing prior studies."
                        ),
                    }
                ],
            },
            {"role": "user", "content": content},
        ]

    def generate(
        self,
        image: Image.Image | None,
        prompt: str,
        max_new_tokens: int = 256,
        temperature: float = 0.2,
    ) -> str:
        messages = self._messages(image, prompt)
        inputs = self.processor.apply_chat_template(
            messages,
            add_generation_prompt=True,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
        ).to(self.device, dtype=self.model.dtype)

        with self.torch.inference_mode():
            out = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=temperature > 0,
                temperature=max(temperature, 1e-4),
            )

        new_tokens = out[0][inputs["input_ids"].shape[-1] :]
        text = self.processor.decode(new_tokens, skip_special_tokens=True).strip()
        return text
