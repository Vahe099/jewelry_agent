from __future__ import annotations

from typing import Any

from agents.executor import Executor
from agents.interpreter import Interpreter
from agents.planner import Planner
from agents.validator import Validator
from core.config import AgentConfig
from core.llm import LLMClient
from core.logger import setup_logger

logger = setup_logger(__name__)


class Pipeline:
    """Orchestrates the four agent stages: Interpreter → Validator → Planner → Executor."""

    def __init__(self, config: AgentConfig, llm: LLMClient) -> None:
        self.config = config
        self.interpreter = Interpreter(llm, config.stages["interpreter"])
        self.validator = Validator(llm, config.stages["validator"])
        self.planner = Planner(llm, config.stages["planner"])
        self.executor = Executor(llm, config.stages["executor"])

    def run(self, raw_input: str) -> dict[str, Any]:
        """Run input through all four stages and return the full trace."""
        logger.info("=== Pipeline start | input=%.80r ===", raw_input)

        interpreted = self.interpreter.run(raw_input)
        validated = self.validator.run(interpreted)
        plan = self.planner.run(validated)
        output = self.executor.run(plan)

        logger.info("=== Pipeline complete ===")
        return {
            "input": raw_input,
            "interpreted": interpreted,
            "validated": validated,
            "plan": plan,
            "output": output,
        }
