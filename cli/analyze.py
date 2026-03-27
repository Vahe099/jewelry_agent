from __future__ import annotations

import json
from pathlib import Path

from agents.vision_analyzer import VisionAnalyzer
from core.config import load_config
from core.llm import OpenAIClient, get_llm_client


def run_analyze(image_paths: list[str], agent_json: str = "agent.json") -> str:
    config = load_config(agent_json)
    llm = get_llm_client(config)

    if not isinstance(llm, OpenAIClient):
        raise TypeError(
            f"Vision analysis requires model_provider 'openai', got {config.model_provider!r}"
        )

    for path in image_paths:
        p = Path(path)
        if not p.exists():
            raise FileNotFoundError(f"Image not found: {path}")
        if not p.is_file():
            raise ValueError(f"Not a file: {path}")

    result = VisionAnalyzer(llm, config.stages["analyzer"]).run(image_paths)
    return json.dumps(result, indent=2, ensure_ascii=False)
