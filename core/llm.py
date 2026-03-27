from __future__ import annotations

import os
from abc import ABC, abstractmethod
from typing import Optional

from core.config import AgentConfig
from core.logger import setup_logger

logger = setup_logger(__name__)


class LLMClient(ABC):
    @abstractmethod
    def complete(
        self,
        system: str,
        user: str,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
    ) -> str:
        pass


class OpenAIClient(LLMClient):
    def __init__(
        self,
        api_key: str,
        model: str,
        default_temperature: float,
        default_max_tokens: int,
    ) -> None:
        from openai import OpenAI

        self._client = OpenAI(api_key=api_key)
        self.model = model
        self.default_temperature = default_temperature
        self.default_max_tokens = default_max_tokens

    def complete(
        self,
        system: str,
        user: str,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
    ) -> str:
        temp = temperature if temperature is not None else self.default_temperature
        tokens = max_tokens if max_tokens is not None else self.default_max_tokens

        logger.debug("OpenAI call model=%s temp=%s max_tokens=%s", self.model, temp, tokens)
        response = self._client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            temperature=temp,
            max_tokens=tokens,
        )
        return response.choices[0].message.content or ""

    def complete_with_images(
        self,
        system: str,
        image_data_urls: list[str],
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
    ) -> str:
        temp = temperature if temperature is not None else self.default_temperature
        tokens = max_tokens if max_tokens is not None else self.default_max_tokens

        logger.debug(
            "OpenAI vision call model=%s images=%d temp=%s max_tokens=%s",
            self.model, len(image_data_urls), temp, tokens,
        )
        content: list[dict] = [
            {"type": "text", "text": "Analyze these three images of the same jewelry item."}
        ]
        for url in image_data_urls:
            content.append({"type": "image_url", "image_url": {"url": url}})

        response = self._client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": content},
            ],
            temperature=temp,
            max_tokens=tokens,
        )
        return response.choices[0].message.content or ""


class ClaudeClient(LLMClient):
    def __init__(
        self,
        api_key: str,
        model: str,
        default_temperature: float,
        default_max_tokens: int,
    ) -> None:
        from anthropic import Anthropic

        self._client = Anthropic(api_key=api_key)
        self.model = model
        self.default_temperature = default_temperature
        self.default_max_tokens = default_max_tokens

    def complete(
        self,
        system: str,
        user: str,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
    ) -> str:
        temp = temperature if temperature is not None else self.default_temperature
        tokens = max_tokens if max_tokens is not None else self.default_max_tokens

        logger.debug("Claude call model=%s temp=%s max_tokens=%s", self.model, temp, tokens)
        response = self._client.messages.create(
            model=self.model,
            max_tokens=tokens,
            temperature=temp,
            system=system,
            messages=[{"role": "user", "content": user}],
        )
        return response.content[0].text


def get_llm_client(config: AgentConfig) -> LLMClient:
    provider = config.model_provider.lower()

    if provider == "openai":
        api_key = os.getenv("OPENAI_API_KEY", "")
        if not api_key:
            raise EnvironmentError("OPENAI_API_KEY is not set in environment / .env")
        return OpenAIClient(
            api_key=api_key,
            model=config.model,
            default_temperature=config.temperature,
            default_max_tokens=config.max_tokens,
        )

    if provider == "claude":
        api_key = os.getenv("ANTHROPIC_API_KEY", "")
        if not api_key:
            raise EnvironmentError("ANTHROPIC_API_KEY is not set in environment / .env")
        return ClaudeClient(
            api_key=api_key,
            model=config.model,
            default_temperature=config.temperature,
            default_max_tokens=config.max_tokens,
        )

    raise ValueError(
        f"Unsupported model_provider {config.model_provider!r}. Use 'openai' or 'claude'."
    )
