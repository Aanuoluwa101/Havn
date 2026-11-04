"""Embedding generation (Gemini) and the construction of `embedding_text`.

Runs once, at ingestion. The chat agent never embeds a property -- it only
compares a query vector against vectors already in the table. If anything ever
calls this from the chat loop for a stored property, that is a regression.

`embedding_text` is stored alongside the vector deliberately: without the exact
text that was embedded, a bad match is undebuggable.
"""
from __future__ import annotations

import math
from typing import Iterable, Sequence, TYPE_CHECKING

from google.genai import types

if not __package__:
    # Run as a plain file (python havn/embedding.py): put the project root on the path so
    # the `havn` package imports below resolve.
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from havn.config import EMBEDDING_DIM, EMBEDDING_MODEL
from havn.llm.gemini_client import get_client

if TYPE_CHECKING:  # avoids a cycle: extract -> llm -> config, embedding -> extract
    from havn.extract import Extraction


def _normalise(vector: Sequence[float]) -> list[float]:
    """Re-normalise to unit length.

    gemini-embedding-2 only returns normalised vectors at its full 3072
    dimensions. We truncate to 1536 (Matryoshka), and a truncated vector is no
    longer unit-length, so cosine/L2 comparisons drift unless we renormalise
    here. Getting this wrong degrades ranking quietly rather than loudly.
    """
    norm = math.sqrt(sum(value * value for value in vector))
    if norm == 0:
        return list(vector)
    return [value / norm for value in vector]


def _embed(texts: Sequence[str], task_type: str) -> list[list[float]]:
    response = get_client().models.embed_content(
        model=EMBEDDING_MODEL,
        contents=list(texts),
        config=types.EmbedContentConfig(
            task_type=task_type,
            output_dimensionality=EMBEDDING_DIM,
        ),
    )
    return [_normalise(item.values) for item in response.embeddings]


def embed_document(text: str) -> list[float]:
    """Embed a property for storage."""
    return _embed([text], "RETRIEVAL_DOCUMENT")[0]


def embed_documents(texts: Sequence[str]) -> list[list[float]]:
    return _embed(texts, "RETRIEVAL_DOCUMENT")


def embed_query(text: str) -> list[float]:
    """Embed a user's soft preferences at chat time.

    Asymmetric task types matter: a query embedded as a document ranks worse
    than one embedded as a query, even against identical stored vectors.
    """
    return _embed([text], "RETRIEVAL_QUERY")[0]


def _clean(values: Iterable[str | None]) -> list[str]:
    return [v.strip() for v in values if v and v.strip()]


def build_embedding_text(
    extraction: "Extraction",
    *,
    media_description: str | None = None,
    other_notes: Sequence[str] = (),
) -> str:
    """Assemble the text that actually gets embedded.

    Hard filters (bedrooms, area, rent) are handled by the SQL WHERE clause, so
    what belongs here is the *soft* description a renter would phrase in prose:
    finish, atmosphere, layout, what the footage showed. The raw listing text is
    deliberately not pasted in -- it is mostly a fee table, often emoji-padded
    and obfuscated, and embedding it drags every vector toward the same
    boilerplate. Nor is the raw video transcript: walk-through narration is
    mostly hype. Only `other_notes` -- the few points from it a renter might
    search on, like "near schools" -- go in.

    `media_description` is prose from `havn.media.describe_media`, which leaves
    out defects on purpose: a vector cannot represent "no damp", so embedding
    concerns would pull a "no damp" query *toward* the damp flats.
    """
    parts: list[str] = []

    descriptor = " ".join(
        _clean([
            extraction.property_type.replace("_", " ") if extraction.property_type else None,
            f"{extraction.bedrooms} bedroom" if extraction.bedrooms else None,
            f"in {extraction.area}" if extraction.area else None,
        ])
    )
    if descriptor:
        parts.append(descriptor)

    if extraction.location_raw:
        parts.append(f"Location: {extraction.location_raw}")
    if extraction.features:
        parts.append("Features: " + ", ".join(_clean(extraction.features)))

    if media_description:
        parts.append(f"Footage shows: {media_description.strip()}")

    if other_notes:
        parts.append("Agent mentions: " + " ".join(_clean(other_notes)))

    if extraction.eligibility_notes:
        parts.append(f"Eligibility: {extraction.eligibility_notes}")

    return "\n".join(parts).strip()
