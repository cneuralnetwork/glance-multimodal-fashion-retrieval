"""Local VLM annotation with schema validation and deterministic metadata merging."""

from __future__ import annotations

import json
import re
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

from .schemas import Garment, ImageRecord
from .taxonomy import canonical_category, canonical_color


class VisionGarment(BaseModel):
    category: str
    color: str | None = None
    attributes: list[str] = Field(default_factory=list)


class VisionAnnotation(BaseModel):
    scene: Literal["office", "urban_street", "park", "home", "other"] | None = None
    activities: list[str] = Field(default_factory=list)
    styles: list[str] = Field(default_factory=list)
    garments: list[VisionGarment] = Field(default_factory=list)
    caption: str = ""
    confidence: Literal["high", "medium", "low"] = "medium"


class VisionAnnotator(ABC):
    @abstractmethod
    def annotate(self, image_path: Path) -> VisionAnnotation:
        raise NotImplementedError


class QwenVisionAnnotator(VisionAnnotator):
    """Qwen2.5-VL JSON annotator; instantiated only in the indexer process."""

    PROMPT = """Inspect this fashion photograph. Return JSON only, matching this schema:
{"scene":"office|urban_street|park|home|other|null","activities":["..."],
"styles":["formal|casual|outerwear"],"garments":[{"category":"...","color":"...|null","attributes":["..."]}],
"caption":"one factual sentence","confidence":"high|medium|low"}.
Do not guess details that are not visible. Keep color attached to its garment."""

    def __init__(self, model_name: str = "Qwen/Qwen2.5-VL-3B-Instruct", device: str = "auto") -> None:
        try:
            import torch
            from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
        except ImportError as exc:  # pragma: no cover - depends on optional ML extra
            raise RuntimeError("Install `.[ml]` to run Qwen annotation.") from exc
        self._torch = torch
        self.processor = AutoProcessor.from_pretrained(model_name)
        self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            model_name, torch_dtype="auto", device_map="auto" if device == "auto" else None
        )
        if device != "auto":
            self.model.to(device)

    def annotate(self, image_path: Path) -> VisionAnnotation:  # pragma: no cover - heavyweight model path
        from PIL import Image

        with Image.open(image_path) as image:
            messages = [{"role": "user", "content": [{"type": "image", "image": image}, {"type": "text", "text": self.PROMPT}]}]
            prompt = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            inputs = self.processor(text=[prompt], images=[image], return_tensors="pt", padding=True)
            inputs = inputs.to(self.model.device)
            generated = self.model.generate(**inputs, max_new_tokens=300, do_sample=False)
            answer = self.processor.batch_decode(generated[:, inputs.input_ids.shape[1] :], skip_special_tokens=True)[0]
        return parse_annotation_json(answer)


class MetadataOnlyAnnotator(VisionAnnotator):
    """Safe fallback: preserves native labels but deliberately emits no invented visual facts."""

    def annotate(self, image_path: Path) -> VisionAnnotation:
        return VisionAnnotation(caption="", confidence="low")


def parse_annotation_json(text: str) -> VisionAnnotation:
    clean = re.sub(r"^```(?:json)?|```$", "", text.strip(), flags=re.MULTILINE).strip()
    start, end = clean.find("{"), clean.rfind("}")
    if start < 0 or end < start:
        raise ValueError("VLM response does not contain a JSON object")
    return VisionAnnotation.model_validate(json.loads(clean[start : end + 1]))


def merge_annotation(record: ImageRecord, annotation: VisionAnnotation) -> ImageRecord:
    """Native Fashionpedia clothing labels win; VLM enriches scene/style/context only."""

    native_garments = record.garments
    garments = native_garments or [
        Garment(
            id=f"{record.image_id}-vlm-{index}",
            category=canonical_category(garment.category),
            color=canonical_color(garment.color),
            attributes=garment.attributes,
            confidence=annotation.confidence,
        )
        for index, garment in enumerate(annotation.garments)
    ]
    return record.model_copy(
        update={
            "scene": annotation.scene or record.scene,
            "activities": annotation.activities or record.activities,
            "styles": annotation.styles or record.styles,
            "garments": garments,
            "caption": annotation.caption or record.caption,
            "confidence": record.confidence if record.confidence in {"native", "audited"} else annotation.confidence,
        }
    )

