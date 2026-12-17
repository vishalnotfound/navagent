"""Runtime settings, read from the environment (and a ``.env`` file if present).

The LLM provider is chosen by one setting, ``LLM_PROVIDER``:

* ``openai`` - any OpenAI-compatible endpoint (``OPENAI_BASE_URL``, ``OPENAI_MODEL``, ``OPENAI_API_KEY``)
* ``ollama`` - a local Ollama model (``OLLAMA_HOST``, ``OLLAMA_MODEL``)
* ``stub``   - the deterministic offline policy used by the tests (default when unset)
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PROVIDERS = ("openai", "ollama", "stub")


def _float(env: Mapping[str, str], key: str, default: float) -> float:
    try:
        return float(env.get(key, default))
    except (TypeError, ValueError):
        return default


def _int(env: Mapping[str, str], key: str, default: int) -> int:
    try:
        return int(env.get(key, default))
    except (TypeError, ValueError):
        return default


@dataclass
class Settings:
    provider: str = "stub"
    openai_base_url: str | None = None
    openai_api_key: str | None = None
    openai_model: str | None = None
    openai_reasoning_effort: str = "medium"
    ollama_host: str = "http://localhost:11434"
    ollama_model: str = "qwen2.5:7b-instruct"
    llm_timeout_s: float = 120.0
    llm_temperature: float = 0.0
    llm_max_retries: int = 3
    retry_backoff_s: float = 1.0
    max_agent_steps: int = 30
    planning_margin_m: float = 0.01
    fault_injection: str = ""

    @property
    def model_name(self) -> str:
        if self.provider == "openai":
            return self.openai_model or "unset"
        if self.provider == "ollama":
            return self.ollama_model
        return "rule-based-policy"


def load_settings(env: Mapping[str, str] | None = None, provider_override: str | None = None) -> Settings:
    if env is None:
        try:
            from dotenv import load_dotenv

            load_dotenv(PROJECT_ROOT / ".env", override=False)
            load_dotenv(Path.home() / ".config" / "vavetek" / ".env", override=False)
        except ImportError:  # python-dotenv is optional
            pass
        env = os.environ
    provider = (provider_override or env.get("LLM_PROVIDER") or "stub").strip().lower()
    return Settings(
        provider=provider,
        openai_base_url=env.get("OPENAI_BASE_URL") or None,
        openai_api_key=env.get("OPENAI_API_KEY") or None,
        openai_model=env.get("OPENAI_MODEL") or None,
        openai_reasoning_effort=(env.get("OPENAI_REASONING_EFFORT") or "medium").strip().lower(),
        ollama_host=env.get("OLLAMA_HOST") or "http://localhost:11434",
        ollama_model=env.get("OLLAMA_MODEL") or "qwen2.5:7b-instruct",
        llm_timeout_s=_float(env, "LLM_TIMEOUT_S", 120.0),
        llm_temperature=_float(env, "LLM_TEMPERATURE", 0.0),
        llm_max_retries=max(0, min(3, _int(env, "LLM_MAX_RETRIES", 3))),
        retry_backoff_s=max(0.0, _float(env, "RETRY_BACKOFF_S", 1.0)),
        max_agent_steps=max(4, _int(env, "MAX_AGENT_STEPS", 30)),
        planning_margin_m=max(0.0, _float(env, "PLANNING_MARGIN_M", 0.01)),
        fault_injection=env.get("NAV_FAULT_INJECTION", ""),
    )
