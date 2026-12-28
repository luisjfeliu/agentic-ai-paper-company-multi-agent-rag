"""Environment loading and LLM model factory for the sales team agents."""

import os
from typing import Optional

import dotenv
from pydantic_ai.models.openai import OpenAIChatModel
from pydantic_ai.providers.openai import OpenAIProvider
from pydantic_ai.settings import ModelSettings

DEFAULT_OPENAI_BASE_URL = "https://openai.vocareum.com/v1"
DEFAULT_MODEL_NAME = "gpt-6-luna"


def build_model(model_name: Optional[str] = None) -> OpenAIChatModel:
    """Load credentials from ``.env`` and instantiate the pydantic-ai chat model.

    Defaults to Udacity/Vocareum ``gpt-6-luna`` via ``UDACITY_OPENAI_API_KEY``
    (falling back to ``OPENAI_API_KEY``), setting ``thinking=False`` alongside
    ``reasoning_effort="none"`` as required by ``pydantic-ai`` 2.x for
    ``gpt-6-luna`` tool calls over Chat Completions.
    """
    dotenv.load_dotenv(".env")
    api_key = os.getenv("UDACITY_OPENAI_API_KEY") or os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError(
            "Missing API key: set UDACITY_OPENAI_API_KEY (or OPENAI_API_KEY) in .env."
        )
    base_url = os.getenv("OPENAI_BASE_URL", DEFAULT_OPENAI_BASE_URL)
    resolved_model = (model_name or DEFAULT_MODEL_NAME).strip()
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
