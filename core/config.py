from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv


@dataclass
class StageConfig:
    system_prompt: str
    output_format: str = "text"
    temperature: Optional[float] = None
    max_tokens: Optional[int] = None


@dataclass
class AgentConfig:
    name: str
    description: str
    model_provider: str   # "openai" | "claude"
    model: str
    temperature: float
    max_tokens: int
    stages: dict[str, StageConfig]


def load_config(agent_json_path: str = "agent.json") -> AgentConfig:
    load_dotenv()

    path = Path(agent_json_path)
    if not path.exists():
        raise FileNotFoundError(f"Agent config not found: {agent_json_path}")

    with path.open(encoding="utf-8") as f:
        data = json.load(f)

    stages: dict[str, StageConfig] = {}
    for stage_name, stage_data in data.get("stages", {}).items():
        stages[stage_name] = StageConfig(
            system_prompt=stage_data["system_prompt"],
            output_format=stage_data.get("output_format", "text"),
            temperature=stage_data.get("temperature"),
            max_tokens=stage_data.get("max_tokens"),
        )

    return AgentConfig(
        name=data["name"],
        description=data["description"],
        model_provider=data["model_provider"],
        model=data["model"],
        temperature=data["temperature"],
        max_tokens=data["max_tokens"],
        stages=stages,
    )
