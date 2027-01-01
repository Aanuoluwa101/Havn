"""The web backend: chat, history and feedback over HTTP, for the Next.js app in web/.

    uvicorn havn.api:app --port 8000

Three endpoints, all under one chat session. The browser makes up the session
id ("web-" + 32 hex digits, as the Gradio page does) and keeps it; there are no
accounts.

    GET  /api/sessions/{id}/messages                  the chat so far
    POST /api/sessions/{id}/messages {text}           send a message, get the reply
    POST /api/sessions/{id}/messages/{n}/feedback     thumbs up/down on a reply
    GET  /api/health                                  for an uptime pinger

Sending streams NDJSON, one event a line, so the page can say what is going
on: a `status` as each tool starts ("Searching homes in Lugbe..."), then the
`message`, or an `error` if the turn failed (nothing is saved then, as before).

A reply comes back as segments, markdown text and homes, in order. A home is
cards.card_data: the card is laid out by the frontend, but every figure on it
is still built here from the row, never by the model.

Feedback becomes the Langfuse score `user_feedback` (1 helpful, 0 not, with the
renter's comment) on the trace of the turn that wrote the reply. Its id is fixed
per reply, so changing your mind replaces the score rather than adding one.
"""
from __future__ import annotations

import json
import queue
import threading
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Path
from fastapi.responses import StreamingResponse
from langfuse import get_client as get_langfuse
from pydantic import BaseModel, Field
from sqlalchemy import select, text as sql

from havn.agent import chat_turn
from havn.cards import segments
from havn.db import session_scope
from havn.models import ChatMessage

SESSION_ID = r"^web-[0-9a-f]{32}$"

FAILED_REPLY = ("Sorry, I couldn't get an answer just now. I may be over my rate limit, "
                "so please try again in a minute.")


@asynccontextmanager
async def lifespan(_: FastAPI):
    yield
    get_langfuse().flush()  # the last traces and scores are still in the send buffer


app = FastAPI(title="Havn", lifespan=lifespan)


class SendBody(BaseModel):
    text: str = Field(min_length=1, max_length=2000)


class FeedbackBody(BaseModel):
    helpful: bool
    comment: str | None = Field(default=None, max_length=1000)


def _message(id: int | None, role: str, content: str, trace_id: str | None) -> dict:
    return {
        "id": id,
        "role": role,
        "segments": segments(content) if role == "assistant" else [{"type": "text", "text": content}],
        "can_rate": role == "assistant" and id is not None and trace_id is not None,
    }


@app.get("/api/sessions/{session_id}/messages")
def history(session_id: str = Path(pattern=SESSION_ID)) -> list[dict]:
    with session_scope() as session:
        rows = session.execute(
            select(ChatMessage).where(ChatMessage.session_id == session_id).order_by(ChatMessage.id)
        ).scalars().all()
        saved = [(row.id, row.role, row.content, row.trace_id) for row in rows]
    return [_message(*row) for row in saved]


def status(tool: str, raw_arguments: str) -> str:
    """What the renter is told while a tool runs."""
    try:
        arguments = json.loads(raw_arguments or "{}")
    except json.JSONDecodeError:
        arguments = {}
    areas = " and ".join(arguments.get("areas") or [arguments.get("area") or ""]).strip()
    if tool == "search_properties":
        return f"Searching homes in {areas}…" if areas else "Searching homes…"
    if tool == "get_property_details":
        return f"Looking at {arguments.get('ref') or 'that home'}…"
    if tool == "get_area_profile":
        return f"Reading my notes on {areas}…" if areas else "Reading my area notes…"
    return "Working on it…"


@app.post("/api/sessions/{session_id}/messages")
def send(body: SendBody, session_id: str = Path(pattern=SESSION_ID)) -> StreamingResponse:
    text = body.text.strip()
    if not text:
        raise HTTPException(422, "The message is empty.")
    events: queue.Queue = queue.Queue()

    def work() -> None:
        try:
            turn = chat_turn(session_id, text,
                             on_tool=lambda tool, args: events.put({"type": "status", "text": status(tool, args)}))
            events.put({"type": "message",
                        "message": _message(turn.message_id, "assistant", turn.reply, turn.trace_id)})
        except Exception as exc:  # noqa: BLE001 -- nothing was saved, so the renter can just resend
            print(f"[havn.api] {session_id}: {exc!r}")
            events.put({"type": "error", "detail": FAILED_REPLY})
        events.put(None)

    def stream():
        while (event := events.get()) is not None:
            yield json.dumps(event, ensure_ascii=False) + "\n"

    threading.Thread(target=work, daemon=True).start()
    # No-buffering hints, so proxies pass each line on as it comes.
    return StreamingResponse(stream(), media_type="application/x-ndjson",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


@app.post("/api/sessions/{session_id}/messages/{message_id}/feedback", status_code=204)
def feedback(body: FeedbackBody, message_id: int, session_id: str = Path(pattern=SESSION_ID)) -> None:
    with session_scope() as session:
        row = session.execute(select(ChatMessage).where(
            ChatMessage.id == message_id, ChatMessage.session_id == session_id, ChatMessage.role == "assistant",
        )).scalars().first()
        trace_id = row.trace_id if row else None
    if row is None:
        raise HTTPException(404, "No such reply in this chat.")
    if trace_id is None:
        raise HTTPException(409, "This reply was saved before feedback existed.")
    comment = (body.comment or "").strip() or None
    get_langfuse().create_score(
        name="user_feedback", value=1 if body.helpful else 0, data_type="BOOLEAN",
        trace_id=trace_id, score_id=f"feedback-{message_id}", comment=comment,
    )


@app.api_route("/api/health", methods=["GET", "HEAD"])
def health() -> dict:
    """For an uptime pinger (some send HEAD). Render's free instance sleeps after
    15 minutes idle, and Supabase pauses a project after a week unused: the
    query keeps the database in use too."""
    with session_scope() as session:
        session.execute(sql("select 1"))
    return {"ok": True}
