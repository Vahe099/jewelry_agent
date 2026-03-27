from __future__ import annotations

import json
from typing import Any

from agents.base import BaseAgent
from core.logger import setup_logger

logger = setup_logger(__name__)


class Executor(BaseAgent):
    """Stage 4 — execute the plan and produce the final user-facing output."""

    def run(self, plan: list[dict[str, Any]]) -> str:
        logger.info("Executor: executing %d-step plan", len(plan))
        prompt = json.dumps(plan, ensure_ascii=False, indent=2)
        response = self._call_llm(prompt)
        logger.info("Executor: output ready (%d chars)", len(response))
        return response
