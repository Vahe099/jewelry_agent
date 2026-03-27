from __future__ import annotations

import json
from typing import Any

from agents.base import BaseAgent
from core.logger import setup_logger

logger = setup_logger(__name__)


class Planner(BaseAgent):
    """Stage 3 — build an ordered list of execution steps from validated data."""

    def run(self, validated: dict[str, Any]) -> list[dict[str, Any]]:
        logger.info("Planner: building execution plan")
        prompt = json.dumps(validated, ensure_ascii=False, indent=2)
        response = self._call_llm(prompt)
        result = self._parse_json(response)

        # Normalise: accept either a bare list or {"steps": [...]}
        if isinstance(result, dict):
            result = result.get("steps", [result])

        logger.info("Planner: %d steps planned", len(result))
        return result
