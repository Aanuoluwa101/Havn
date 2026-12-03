"""SQLAlchemy models -- the single source of truth for the schema.

Tables are created with `Base.metadata.create_all(engine)` (see
scripts/create_tables.py). The one thing that is NOT defined here is the
`vector` extension itself, which is a one-time Postgres environment step run
by hand in Supabase's SQL editor.

No Alembic yet: the schema is still being shaped. Add migrations once it is
stable and holds data worth preserving.
"""
from __future__ import annotations

import datetime
import uuid

from pgvector.sqlalchemy import Vector
from sqlalchemy import (
    ARRAY,
    Boolean,
    Column,
    DateTime,
    Identity,
    Integer,
    Numeric,
    String,
    Text,
)
from sqlalchemy.dialects.postgresql import JSONB, UUID
from sqlalchemy.orm import declarative_base

if not __package__:
    # Run as a plain file (python havn/models.py): put the project root on the path so
    # the `havn` package imports below resolve.
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from havn.config import EMBEDDING_DIM

Base = declarative_base()


class Property(Base):
    """One row per property -- deliberately NOT one row per agent listing.

    Nigerian rentals are commonly non-exclusive, so the same unit can reach us
    from several agents with different fee stacks. Modelling that as a
    properties/listings split was designed and dropped for the demo: one
    property, one contact, one fee quote. A second agent's message about a
    known unit is a human decision at ingestion, not a second row.
    """

    __tablename__ = "properties"

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    # The readable ref renters and the agent use: code 14 is "H14". Postgres
    # numbers it; never reused. Added by hand ALTER in November 2026, existing
    # rows numbered by created_at.
    code = Column(Integer, Identity(always=True), unique=True, nullable=False)
    bedrooms = Column(Integer)
    property_type = Column(String)          # controlled vocabulary, see havn/vocab.py
    area = Column(String)                   # canonical district, e.g. "Lugbe"
    location_raw = Column(Text)
    # Named places within the district ("Trademore Estate", "Von Road"), spelled
    # as in the district's list in area_profiles.places, chosen by the human at
    # review. Used to pick area findings for this home; never a search filter.
    places = Column(ARRAY(Text))
    lat = Column(Numeric)
    lng = Column(Numeric)

    rent = Column(Numeric)
    caution_fee = Column(Numeric)
    agency_legal_pct = Column(Numeric)      # combined agency+legal, as a percentage of rent
    service_charge = Column(Numeric)
    management_fee = Column(Numeric)        # kept separate from service charge
    management_fee_is_percent = Column(Boolean, default=False)
    inspection_fee = Column(Numeric)
    # Everything outside the named fees, summed, with the agent's own wording
    # kept alongside it. A JSONB blob per fee was designed and dropped: at seed
    # scale the long tail is one line of text, and a number plus a note is
    # enough for both the move-in total and an honest answer in chat.
    other_fees = Column(Numeric)
    other_fees_note = Column(Text)
    other_fees_recurring = Column(Boolean, default=False)
    # What the agent said the package comes to, when they said it at all. Stored
    # rather than resolved: our computed total excludes recurring fees theirs
    # usually includes, and the gap is a confidence note, not an error.
    stated_total_package = Column(Numeric)
    total_move_in_cost = Column(Numeric)    # derived; see havn/fees.py

    eligibility_notes = Column(Text)
    # Points the agent made only in the video that footage cannot show ("near
    # schools"), worded as the agent's claim. Unverified; see havn/extract.py.
    other_notes = Column(ARRAY(Text))
    contact_number = Column(String)
    source = Column(String, default="whatsapp_agent")
    # Which input produced this row (e.g. "listings/7"), so the human at the
    # review step can tell a re-run from a genuinely new property.
    source_ref = Column(String)
    raw_description = Column(Text)

    photo_urls = Column(ARRAY(Text))
    video_urls = Column(ARRAY(Text))
    # Speech and on-screen text from the media, verbatim (havn/media.py).
    video_transcript = Column(Text)
    # One MediaAnalysis over every photo and video together, not one per kind:
    # each observation cites its own source ("video 1 @ 01:23", "photo 3").
    media_tags = Column(JSONB)

    # Store the text that was actually embedded, not just the vector -- without
    # it a bad match is undebuggable.
    embedding_text = Column(Text)
    embedding = Column(Vector(EMBEDDING_DIM))

    confidence_notes = Column(JSONB)
    created_at = Column(DateTime, default=datetime.datetime.utcnow)

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return (
            f"<Property {self.property_type} in {self.area} "
            f"@ {self.rent} ({self.source_ref})>"
        )


class AreaProfile(Base):
    """What is known about one district, street-level findings included.

    `places` is the district's list of named places, the district itself
    included, each with the date it was last researched (null: never). Ingestion
    adds new places to it unresearched; research is a separate, human-approved
    step (see havn/places.py). Each signal names exactly one of those places, so
    one estate's flooding is not told as the whole district's, and carries its
    source and as-of date so the agent hedges instead of asserting.

    A row can exist before any research: ingestion creates it to hold the place
    list. Its signals and `searched_on` dates count only once `curated_at` is set.
    """

    __tablename__ = "area_profiles"

    area = Column(String, primary_key=True)
    summary = Column(Text)
    places = Column(JSONB)           # [{"name", "searched_on"}]
    signals = Column(JSONB)          # [{"topic", "place", "finding", "source_type", "source_url", "as_of"}]
    curated_by = Column(String)
    curated_at = Column(DateTime)
    updated_at = Column(DateTime, default=datetime.datetime.utcnow)


class ChatMessage(Base):
    """One user or assistant message; the conversation's source of truth.

    Text only: tool calls and results stay out of what is replayed to the model
    (they live in `tool_call_log`, joined on session_id), which keeps requests
    small. The id is a plain counter rather than a UUID because it is also the
    message order, and two timestamps can tie.
    """

    __tablename__ = "messages"

    id = Column(Integer, primary_key=True, autoincrement=True)
    session_id = Column(String, nullable=False, index=True)
    role = Column(String, nullable=False)   # "user" or "assistant"
    content = Column(Text, nullable=False)
    # The Langfuse trace of the turn that produced an assistant reply, so a
    # renter's thumbs up/down lands on it as a score. Added by hand ALTER.
    trace_id = Column(String)
    created_at = Column(DateTime, default=datetime.datetime.utcnow)


class ModelCallLog(Base):
    """One row per call to the chat model, failed ones included.

    A turn makes several calls, so summing by session_id gives what a chat cost.
    Latency includes any time the SDK spent waiting out a 429, which is why a
    slow call with few tokens usually means the rate limit, not a slow model.
    """

    __tablename__ = "model_call_log"

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    session_id = Column(String, index=True)
    model = Column(String)
    prompt_tokens = Column(Integer)         # null when the call failed
    cached_tokens = Column(Integer)         # the part of prompt_tokens Groq served from its cache
    completion_tokens = Column(Integer)     # reasoning included
    latency_ms = Column(Integer)
    error = Column(Text)                    # null when the call succeeded
    created_at = Column(DateTime, default=datetime.datetime.utcnow)


class ToolCallLog(Base):
    """Plain tracing table -- sufficient at this scale; no Langfuse/Braintrust."""

    __tablename__ = "tool_call_log"

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    session_id = Column(String)
    tool_name = Column(String)
    arguments = Column(JSONB)
    result_summary = Column(JSONB)
    latency_ms = Column(Integer)
    created_at = Column(DateTime, default=datetime.datetime.utcnow)
