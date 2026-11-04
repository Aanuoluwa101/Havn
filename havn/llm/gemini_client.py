"""Shared Gemini client, for media analysis and embeddings."""
from __future__ import annotations

from google import genai
from google.genai import types

if not __package__:
    # Run as a plain file (python havn/llm/gemini_client.py): put the project root
    # on the path so the `havn` package imports below resolve.
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from havn.config import load_settings

_client: genai.Client | None = None


def get_client() -> genai.Client:
    global _client
    if _client is None:
        # Three attempts, not the SDK default: it retries 503s silently with
        # backoff, so an overloaded model looked like a slow one for minutes.
        # Ingestion is offline -- failing visibly and re-running later is fine.
        _client = genai.Client(
            api_key=load_settings().gemini_api_key,
            http_options=types.HttpOptions(
                retry_options=types.HttpRetryOptions(attempts=3)
            ),
        )
    return _client
