"""
LangChain-backed LLM client with:
  - provider routing (ollama vs gemini) via LangChain chat model classes,
    so both the LangChain and LLM Integration parts of the stack are real,
    not just a label.
  - a local, file-based RPD counter so we never blow past the free-tier caps
    shown in AI Studio (Rate Limit page), even across multiple Airflow runs
    and both LangGraph pipelines.
"""

import json
import os
import re
import time
from datetime import date
from functools import lru_cache
from pathlib import Path

from langchain_core.messages import HumanMessage, SystemMessage

from agents.config import GEMINI_API_KEY_ENV, OLLAMA_BASE_URL, ModelSpec

USAGE_FILE = Path(os.getenv("RPD_USAGE_FILE", "/tmp/ai_defence_lab_rpd_usage.json"))


class RateLimitExceeded(Exception):
    pass


def _load_usage() -> dict:
    if USAGE_FILE.exists():
        try:
            return json.loads(USAGE_FILE.read_text())
        except json.JSONDecodeError:
            return {}
    return {}


def _save_usage(usage: dict) -> None:
    USAGE_FILE.write_text(json.dumps(usage))


def _check_and_increment_rpd(model_name: str, rpd_budget: int | None) -> None:
    """Raise RateLimitExceeded before we'd exceed the model's daily cap."""
    if rpd_budget is None:
        return  # local model, no cap

    today = date.today().isoformat()
    usage = _load_usage()
    day_bucket = usage.setdefault(today, {})
    used = day_bucket.get(model_name, 0)

    if used >= rpd_budget:
        raise RateLimitExceeded(
            f"{model_name} has hit its free-tier RPD budget ({rpd_budget}). "
            f"Resets at midnight Pacific Time. Falling back is recommended."
        )

    day_bucket[model_name] = used + 1
    _save_usage(usage)


@lru_cache(maxsize=8)
def get_chat_model(spec: ModelSpec):
    """
    Returns a cached LangChain chat model instance for this ModelSpec.
    Cached because both LangGraph pipelines call this per-node, per-run.
    """
    if spec.provider == "ollama":
        from langchain_community.chat_models import ChatOllama

        return ChatOllama(model=spec.model_name, base_url=OLLAMA_BASE_URL, format="json")

    elif spec.provider == "gemini":
        from langchain_google_genai import ChatGoogleGenerativeAI

        api_key = os.environ.get(GEMINI_API_KEY_ENV)
        if not api_key:
            raise RuntimeError(f"Set {GEMINI_API_KEY_ENV} in your environment (.env file).")
        return ChatGoogleGenerativeAI(
            model=spec.model_name,
            google_api_key=api_key,
            generation_config={"response_mime_type": "application/json"},
        )

    raise ValueError(f"Unknown provider: {spec.provider}")


def _extract_json(text: str) -> dict:
    """Models occasionally wrap JSON in ```json fences despite instructions -- strip them."""
    cleaned = re.sub(r"^```(json)?|```$", "", text.strip(), flags=re.MULTILINE).strip()
    return json.loads(cleaned)


def invoke_json(spec: ModelSpec, system_prompt: str, user_prompt: str, retries: int = 2) -> dict:
    """
    Rate-limit-checked, LangChain-routed call that returns parsed JSON.
    Used by every LangGraph node in both the attack and defense graphs.
    """
    _check_and_increment_rpd(spec.model_name, spec.rpd_budget)
    chat_model = get_chat_model(spec)
    messages = [SystemMessage(content=system_prompt), HumanMessage(content=user_prompt)]

    last_err = None
    for attempt in range(retries + 1):
        try:
            response = chat_model.invoke(messages)
            return _extract_json(response.content)
        except Exception as e:  # rate limit / transient / parse errors
            last_err = e
            if attempt < retries:
                time.sleep(2 ** attempt)  # exponential backoff
            else:
                raise last_err
