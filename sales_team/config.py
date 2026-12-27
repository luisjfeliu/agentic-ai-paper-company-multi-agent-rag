"""Environment loading and LLM model factory for the sales team agents."""

import os

import dotenv
from pydantic_ai.models.openai import OpenAIChatModel
from pydantic_ai.providers.openai import OpenAIProvider
from pydantic_ai.settings import ModelSettings

DEFAULT_OPENAI_BASE_URL = "https://openai.vocareum.com/v1"
DEFAULT_MODEL_NAME = "gpt-6-luna"


def build_model() -> OpenAIChatModel:
    """Load credentials from ``.env`` and instantiate the pydantic-ai chat model.

    Reads ``UDACITY_OPENAI_API_KEY`` (falling back to ``OPENAI_API_KEY``) and
    sets ``thinking=False`` alongside ``reasoning_effort="none"``, which is
    required by ``pydantic-ai`` 2.x for ``gpt-6-luna`` tool calls over Chat
    Completions.
    """
    dotenv.load_dotenv(".env")
    api_key = os.getenv("UDACITY_OPENAI_API_KEY") or os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError(
            "Missing API key: set UDACITY_OPENAI_API_KEY (or OPENAI_API_KEY) in .env."
        )
    base_url = os.getenv("OPENAI_BASE_URL", DEFAULT_OPENAI_BASE_URL)
    provider = OpenAIProvider(base_url=base_url, api_key=api_key)
    return OpenAIChatModel(
        model_name=DEFAULT_MODEL_NAME,
        provider=provider,
        settings=ModelSettings(
            thinking=False,
            extra_body={"reasoning_effort": "none"},
        ),
    )
