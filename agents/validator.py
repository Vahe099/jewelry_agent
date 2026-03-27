from __future__ import annotations

import json
from typing import Any

from agents.base import BaseAgent
from core.logger import setup_logger

logger = setup_logger(__name__)


class Validator(BaseAgent):
    """Stage 2 — validate and correct the interpreter's structured output."""

    def run(self, interpreted: dict[str, Any]) -> dict[str, Any]:
        logger.info("Validator: validating interpreted data")
        prompt = json.dumps(interpreted, ensure_ascii=False, indent=2)
        response = self._call_llm(prompt)
        result = self._parse_json(response)
        logger.debug("Validator output: %s", json.dumps(result, ensure_ascii=False))
        return result
