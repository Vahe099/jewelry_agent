from __future__ import annotations

import json

from core.config import load_config
from core.llm import get_llm_client
from core.logger import setup_logger
from core.pipeline import Pipeline

logger = setup_logger(__name__)


def run_single(
    raw_input: str,
    agent_json: str = "agent.json",
    verbose: bool = False,
) -> str:
    config = load_config(agent_json)
    llm = get_llm_client(config)
    pipeline = Pipeline(config, llm)

    result = pipeline.run(raw_input)

    if verbose:
        _section("Interpreted", json.dumps(result["interpreted"], indent=2, ensure_ascii=False))
        _section("Validated", json.dumps(result["validated"], indent=2, ensure_ascii=False))
        _section("Plan", json.dumps(result["plan"], indent=2, ensure_ascii=False))
        _section("Output")

    return result["output"]


def _section(title: str, body: str = "") -> None:
    print(f"\n{'─' * 40}")
    print(f"  {title}")
    print(f"{'─' * 40}")
    if body:
        print(body)
