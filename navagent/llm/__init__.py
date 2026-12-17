"""LLM providers, selected by one setting (``LLM_PROVIDER``)."""
from __future__ import annotations

from ..config import PROVIDERS, Settings
from ..errors import LLMError
from .base import LLMClient, LLMResponse, ToolCall
from .stub import ScriptedLLM, StubLLM


def create_llm(settings: Settings) -> LLMClient:
    provider = settings.provider
    if provider == "stub":
        return StubLLM()
    if provider == "openai":
        from .openai_compat import OpenAICompatibleClient

        return OpenAICompatibleClient(
            model=settings.openai_model,
            api_key=settings.openai_api_key,
            base_url=settings.openai_base_url,
            reasoning_effort=settings.openai_reasoning_effort,
            timeout=settings.llm_timeout_s,
            temperature=settings.llm_temperature,
        )
    if provider == "ollama":
        from .ollama import OllamaClient

        return OllamaClient(
            model=settings.ollama_model,
            host=settings.ollama_host,
            timeout=settings.llm_timeout_s,
            temperature=settings.llm_temperature,
        )
    raise LLMError(f"unknown LLM_PROVIDER '{provider}' (use one of: {', '.join(PROVIDERS)})")


__all__ = ["LLMClient", "LLMResponse", "ToolCall", "StubLLM", "ScriptedLLM", "create_llm"]
