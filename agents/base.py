from __future__ import annotations

import json
import re
from abc import ABC, abstractmethod
from typing import Any

from core.config import StageConfig
from core.llm import LLMClient
from core.logger import setup_logger

logger = setup_logger(__name__)


class BaseAgent(ABC):
    def __init__(self, llm: LLMClient, config: StageConfig) -> None:
        self.llm = llm
        self.config = config

    def _call_llm(self, user_prompt: str) -> str:
        return self.llm.complete(
            system=self.config.system_prompt,
            user=user_prompt,
            temperature=self.config.temperature,
            max_tokens=self.config.max_tokens,
        )

    def _parse_json(self, text: str) -> Any:
        """Extract JSON from LLM response, handling markdown code fences."""
        text = text.strip()
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            pass

        match = re.search(r"```(?:json)?\s*([\s\S]*?)```", text)
        if match:
            try:
                return json.loads(match.group(1).strip())
            except json.JSONDecodeError:
                pass

        logger.warning("Could not parse JSON from LLM response; wrapping as raw_response")
        return {"raw_response": text}

    @abstractmethod
    def run(self, input_data: Any) -> Any:
        pass
