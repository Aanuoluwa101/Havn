"""Environment + model configuration.

Model choices are pinned here rather than scattered through the pipeline so the
cost-tiering rule (cheap/free first, escalate only on low confidence) is visible
in one place.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env")

# --- models -----------------------------------------------------------------
# Groq for text extraction: the agent's message and the video transcript go
# through the same structured call. Groq rotates its dev tier fast, so a 404 on
# this ID is the expected failure; `python havn/llm/groq_client.py` checks it.
GROQ_EXTRACTION_MODEL = "qwen/qwen3.8-27b"

# Groq for the chat agent's tool-calling loop. A different model from extraction
# on purpose: Groq's free-tier quota is per model (8,000 tokens a minute each),
# so chatting does not eat into ingestion. gpt-oss-120b over qwen because the
# hard part of this loop is judgment and tone, not reading a fee table.
GROQ_AGENT_MODEL = "openai/gpt-oss-120b"

# The chat evals' LLM judge (evals/chat.py). Another family from the agent, so it
# does not share its blind spots; it shares extraction's daily quota instead.
GROQ_JUDGE_MODEL = GROQ_EXTRACTION_MODEL

# Gemini for media: one call per listing over every video and photo together,
# audio included. It replaced Whisper + keyframe-scout + a Groq vision call,
# because a single call can tell that a photo and a video show the same room.
# 3.8-flash was overloaded when benchmarked -- a one-word text reply took 160s --
# while 3.5-flash read a full walk-through in ~10s.
GEMINI_MEDIA_MODEL = "gemini-3.5-flash"

# Gemini for embeddings.
EMBEDDING_MODEL = "gemini-embedding-2"
# 1536, not the 3072 default: pgvector's HNSW/IVFFlat indexes cap at 2000
# dimensions, and this column is fixed at table-creation time. gemini-embedding-2
# is a Matryoshka model, so truncating to 1536 is supported -- but truncated
# vectors must be re-normalised (see havn/embedding.py).
EMBEDDING_DIM = 1536

# --- list prices --------------------------------------------------------------
# What a call would cost on Groq's paid tier, in USD per million tokens. We use
# the free tier and pay nothing; these are sent to Langfuse as an estimate, so
# the traces show what usage would cost. Prices change: re-check when changing
# a model. From console.groq.com/docs/models on 14 November 2026; cached input
# is half price (console.groq.com/docs/prompt-caching).
PRICES_PER_MILLION_USD = {
    GROQ_AGENT_MODEL: {"input": 0.15, "input_cached": 0.075, "output": 0.60},
}

STORAGE_BUCKET = "property-media"

# None of the seed messages carry a phone number, and every one of them came
# through the same agent contact. A listing folder can still override this with
# its own contact.txt.
DEFAULT_CONTACT_NUMBER = "+2348086090949"

NOMINATIM_URL = "https://nominatim.openstreetmap.org/search"
# Nominatim's usage policy requires an identifying User-Agent with contact info.
NOMINATIM_USER_AGENT = os.getenv(
    "NOMINATIM_USER_AGENT", "havn-ingestion/0.1 (aanuayodeji101@gmail.com)"
)


class ConfigError(RuntimeError):
    pass


def _require(name: str) -> str:
    value = os.getenv(name)
    if not value:
        raise ConfigError(
            f"{name} is not set in the environment or {PROJECT_ROOT / '.env'}"
        )
    return value


@dataclass(frozen=True)
class Settings:
    database_url: str
    groq_api_key: str
    gemini_api_key: str
    supabase_api_key: str
    supabase_url: str
    google_geocoding_api_key: str | None


def load_settings() -> Settings:
    return Settings(
        database_url=_require("HAVN_DATABASE_URL"),
        groq_api_key=_require("GROQ_API_KEY"),
        gemini_api_key=_require("GEMINI_API_KEY"),
        supabase_api_key=_require("SUPABASE_API_KEY"),
        supabase_url=_require("SUPABASE_URL"),
        # Optional: Nominatim handles most of these addresses; Google is the
        # escalation path for the ones it can't resolve confidently.
        google_geocoding_api_key=os.getenv("GOOGLE_GEOCODING_API_KEY"),
    )
