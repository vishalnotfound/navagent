"""Runtime settings, read from the environment and ``.env`` files.

Lookup order: environment variables, ``.env`` in the current folder, then
``~/.navagent/.env``. ``LLM_PROVIDER`` picks what reads the requests:

* ``builtin`` - the offline rule-based planner (default, no setup)
* ``openai``  - any OpenAI-compatible endpoint (``OPENAI_BASE_URL``, ``OPENAI_MODEL``, ``OPENAI_API_KEY``)
* ``ollama``  - a local Ollama model (``OLLAMA_HOST``, ``OLLAMA_MODEL``)
"""
from __future__ import annotations

import importlib.util
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping

PROVIDERS = ("builtin", "openai", "ollama")


def home_dir() -> Path:
    """Where NavAgent keeps its settings and scene library."""
    return Path(os.environ.get("NAVAGENT_HOME") or Path.home() / ".navagent")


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
    provider: str = "builtin"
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
    max_attempts: int = 12
    planning_margin_m: float = 0.01

    def model_name(self, provider: str | None = None) -> str | None:
        return {"openai": self.openai_model, "ollama": self.ollama_model}.get(provider or self.provider, "built-in")

    def setup_hint(self, provider: str) -> str | None:
        """What is missing before ``provider`` can be used, or None when it is ready."""
        if provider == "openai":
            if importlib.util.find_spec("openai") is None:
                return "Install the openai package"
            if not self.openai_model:
                return "Set OPENAI_MODEL"
            if not self.openai_api_key and not self.openai_base_url:
                return "Set OPENAI_API_KEY, or OPENAI_BASE_URL for a local server"
        if provider == "ollama" and not self.ollama_model:
            return "Set OLLAMA_MODEL"
        return None


def load_settings(env: Mapping[str, str] | None = None, provider_override: str | None = None) -> Settings:
    if env is None:
        from dotenv import load_dotenv

        load_dotenv(Path.cwd() / ".env", override=False)
        load_dotenv(home_dir() / ".env", override=False)
        env = os.environ
    return Settings(
        provider=(provider_override or env.get("LLM_PROVIDER") or "builtin").strip().lower(),
        openai_base_url=env.get("OPENAI_BASE_URL") or None,
        openai_api_key=env.get("OPENAI_API_KEY") or None,
        openai_model=env.get("OPENAI_MODEL") or None,
        openai_reasoning_effort=(env.get("OPENAI_REASONING_EFFORT") or "medium").strip().lower(),
        ollama_host=env.get("OLLAMA_HOST") or "http://localhost:11434",
        ollama_model=env.get("OLLAMA_MODEL") or "qwen2.5:7b-instruct",
        llm_timeout_s=_float(env, "LLM_TIMEOUT_S", 120.0),
        llm_temperature=_float(env, "LLM_TEMPERATURE", 0.0),
        llm_max_retries=max(0, min(5, _int(env, "LLM_MAX_RETRIES", 3))),
        retry_backoff_s=max(0.0, _float(env, "RETRY_BACKOFF_S", 1.0)),
        max_agent_steps=max(4, _int(env, "MAX_AGENT_STEPS", 30)),
        max_attempts=max(1, min(50, _int(env, "MAX_ATTEMPTS", 12))),
        planning_margin_m=max(0.0, _float(env, "PLANNING_MARGIN_M", 0.01)),
    )
