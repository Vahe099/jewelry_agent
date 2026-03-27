from __future__ import annotations

import json
from typing import Any

from agents.base import BaseAgent
from core.logger import setup_logger

logger = setup_logger(__name__)


class Interpreter(BaseAgent):
    """Stage 1 — parse raw user input into a structured dictionary."""

    def run(self, raw_input: str) -> dict[str, Any]:
        logger.info("Interpreter: processing input (%d chars)", len(raw_input))
        response = self._call_llm(raw_input)
        result = self._parse_json(response)
        logger.debug("Interpreter output: %s", json.dumps(result, ensure_ascii=False))
        return result
