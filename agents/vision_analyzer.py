from __future__ import annotations

import base64
import json
import mimetypes
import re
from pathlib import Path
from typing import Any

from agents.base import BaseAgent
from core.config import StageConfig
from core.llm import OpenAIClient
from core.logger import setup_logger

logger = setup_logger(__name__)

_REQUIRED_KEYS = {
    "jewelry_type", "ring_type", "head_type", "shank_type",
    "main_stone", "secondary_stones", "overall_notes", "warnings",
}

_REPAIR_INSTRUCTION = (
    "Your previous response was not valid JSON or was missing required fields.\n"
    "Return ONLY the corrected JSON object. No markdown fences. No explanation. Raw JSON only.\n\n"
    "Previous response:\n"
)


class VisionAnalyzer(BaseAgent):
    """Analyzes 3 images of the same jewelry item and returns a validated JSON dict."""

    def run(self, image_paths: list[str]) -> dict[str, Any]:
        if len(image_paths) != 3:
            raise ValueError(f"VisionAnalyzer requires exactly 3 images, got {len(image_paths)}")
        if not isinstance(self.llm, OpenAIClient):
            raise TypeError("VisionAnalyzer requires an OpenAIClient (model_provider: openai)")

        logger.info("VisionAnalyzer: encoding %d images", len(image_paths))
        data_urls = self._encode_images(image_paths)

        logger.info("VisionAnalyzer: calling GPT-4o vision")
        raw = self.llm.complete_with_images(
            system=self.config.system_prompt,
            image_data_urls=data_urls,
            temperature=self.config.temperature,
            max_tokens=self.config.max_tokens,
        )

        try:
            return self._parse_vision_response(raw)
        except ValueError:
            logger.warning("VisionAnalyzer: invalid response, retrying with repair prompt")
            raw = self._repair(raw)

        return self._parse_vision_response(raw)

    def _repair(self, bad_response: str) -> str:
        return self.llm.complete(
            system=self.config.system_prompt,
            user=_REPAIR_INSTRUCTION + bad_response,
            temperature=0.0,
            max_tokens=self.config.max_tokens,
        )

    def _parse_vision_response(self, raw: str) -> dict[str, Any]:
        text = raw.strip()

        match = re.search(r"```(?:json)?\s*([\s\S]*?)```", text)
        if match:
            text = match.group(1).strip()

        try:
            data = json.loads(text)
        except json.JSONDecodeError as exc:
            raise ValueError(
                f"Model did not return valid JSON: {exc}\n\nRaw response:\n{raw}"
            ) from exc

        if not isinstance(data, dict):
            raise ValueError(f"Expected a JSON object, got {type(data).__name__}")

        missing = _REQUIRED_KEYS - data.keys()
        if missing:
            raise ValueError(f"Response is missing required fields: {sorted(missing)}")

        return data

    def _encode_images(self, paths: list[str]) -> list[str]:
        data_urls = []
        for p in paths:
            raw_bytes = Path(p).read_bytes()
            mime, _ = mimetypes.guess_type(p)
            mime = mime or "image/jpeg"
            b64 = base64.b64encode(raw_bytes).decode("ascii")
            data_urls.append(f"data:{mime};base64,{b64}")
        return data_urls
