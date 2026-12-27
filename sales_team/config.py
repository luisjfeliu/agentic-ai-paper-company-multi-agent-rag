"""Environment loading and LLM model factory for the sales team agents."""

import os
from typing import Optional

import dotenv
from pydantic_ai.models.openai import OpenAIChatModel
from pydantic_ai.providers.openai import OpenAIProvider
from pydantic_ai.settings import ModelSettings

DEFAULT_OPENAI_BASE_URL = "https://openai.vocareum.com/v1"
DEFAULT_MODEL_NAME = "gpt-6-luna"

DEFAULT_GEMINI_OPENAI_BASE_URL = (
    "https://generativelanguage.googleapis.com/v1beta/openai/"
)
DEFAULT_GEMINI_MODEL_NAME = "gemini-helium"


def build_model(model_name: Optional[str] = None) -> OpenAIChatModel:
    """Load credentials from ``.env`` and instantiate the pydantic-ai chat model.

    Defaults to Udacity/Vocareum ``gpt-6-luna`` via ``UDACITY_OPENAI_API_KEY``
    (falling back to ``OPENAI_API_KEY``), setting ``thinking=False`` alongside
    ``reasoning_effort="none"`` as required by ``pydantic-ai`` 2.x for
    ``gpt-6-luna`` tool calls over Chat Completions.

    Supports an optional Gemini OpenAI-compatible override when
    ``LLM_PROVIDER=gemini`` or ``LLM_MODEL`` starts with ``gemini-`` (reads
    ``GEMINI_API_KEY`` and defaults to ``gemini-helium``).
    """
    dotenv.load_dotenv(".env")
    provider_name = os.getenv("LLM_PROVIDER", "").strip().lower()
    env_model = os.getenv("LLM_MODEL", "").strip()
    requested_model = (model_name or env_model).strip()

    if provider_name == "gemini" or requested_model.lower().startswith("gemini-"):
        gemini_key = os.getenv("GEMINI_API_KEY")
        if not gemini_key:
            raise RuntimeError(
                "Missing Gemini API key: set GEMINI_API_KEY when using LLM_PROVIDER=gemini."
            )
        base_url = os.getenv("GEMINI_OPENAI_BASE_URL", DEFAULT_GEMINI_OPENAI_BASE_URL)
        resolved_model = requested_model or DEFAULT_GEMINI_MODEL_NAME
        provider = OpenAIProvider(base_url=base_url, api_key=gemini_key)
        return OpenAIChatModel(model_name=resolved_model, provider=provider)

    api_key = os.getenv("UDACITY_OPENAI_API_KEY") or os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError(
            "Missing API key: set UDACITY_OPENAI_API_KEY (or OPENAI_API_KEY) in .env."
        )
    base_url = os.getenv("OPENAI_BASE_URL", DEFAULT_OPENAI_BASE_URL)
    resolved_model = requested_model or DEFAULT_MODEL_NAME
    provider = OpenAIProvider(base_url=base_url, api_key=api_key)
    settings = (
        ModelSettings(
            thinking=False,
            extra_body={"reasoning_effort": "none"},
        )
        if resolved_model == "gpt-6-luna"
        else ModelSettings()
    )
    return OpenAIChatModel(
        model_name=resolved_model,
        provider=provider,
        settings=settings,
    )
