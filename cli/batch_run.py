from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from core.config import load_config
from core.llm import get_llm_client
from core.logger import setup_logger
from core.pipeline import Pipeline

logger = setup_logger(__name__)


def run_batch(
    input_file: str,
    output_file: str | None = None,
    agent_json: str = "agent.json",
    verbose: bool = False,
) -> list[dict[str, Any]]:
    config = load_config(agent_json)
    llm = get_llm_client(config)
    pipeline = Pipeline(config, llm)

    raw_lines = Path(input_file).read_text(encoding="utf-8").splitlines()
    inputs = [l.strip() for l in raw_lines if l.strip() and not l.strip().startswith("#")]

    logger.info("Batch run: %d inputs from %s", len(inputs), input_file)
    results: list[dict[str, Any]] = []

    for i, raw_input in enumerate(inputs, 1):
        logger.info("Processing %d/%d", i, len(inputs))
        try:
            result = pipeline.run(raw_input)
            entry: dict[str, Any] = {
                "status": "ok",
                "input": raw_input,
                "output": result["output"],
            }
            if verbose:
                print(f"\n[{i}/{len(inputs)}] {raw_input}")
                print(result["output"])
        except Exception as exc:
            logger.error("Item %d failed: %s", i, exc)
            entry = {"status": "error", "input": raw_input, "error": str(exc)}

        results.append(entry)

    if output_file:
        Path(output_file).write_text(
            json.dumps(results, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        logger.info("Results written to %s", output_file)

    return results
