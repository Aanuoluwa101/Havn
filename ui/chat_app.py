"""Chat with Havn in the browser.

    python ui/chat_app.py

Disposable by design (see CLAUDE.md, Frontend): it calls `run_agent` directly,
and exists to prove retrieval and refinement before the real Next.js UI. The
conversation lives in the `messages` table, so the chat window only displays it.
The browser keeps just the session id, which is what brings a chat back after a
refresh.
"""
from __future__ import annotations

import sys
import uuid
from pathlib import Path

# Run as a plain script: put the project root on the path so the `havn` package
# imports below resolve.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import gradio as gr

from havn.agent import load_history, run_agent
from havn.cards import render

# Not saved, so the renter can simply send the message again.
FAILED_REPLY = (
    "Sorry, I couldn't get an answer just now. I may be over my rate limit, so "
    "please try again in a minute."
)


def _new_session() -> str:
    return f"web-{uuid.uuid4().hex}"


def restore(session_id: str | None) -> tuple[list[dict], str]:
    """Saved replies hold [[H14]] markers; cards are built only for display (havn/cards.py)."""
    session_id = session_id or _new_session()
    history = load_history(session_id, limit=None)
    return [{**m, "content": render(m["content"])} if m["role"] == "assistant" else m for m in history], session_id


def new_chat() -> tuple[list[dict], str]:
    return [], _new_session()


def show_message(text: str, chat: list[dict]) -> tuple[str, list[dict], str]:
    """Put the renter's message on screen at once; replies can take a while."""
    text = text.strip()
    if not text:
        return "", chat, ""
    return "", [*chat, {"role": "user", "content": text}], text


def answer(pending: str, chat: list[dict], session_id: str) -> list[dict]:
    if not pending:
        return chat
    try:
        reply = render(run_agent(session_id, pending))
    except Exception as exc:  # noqa: BLE001
        print(f"[ui.chat_app] {session_id}: {exc!r}")
        reply = FAILED_REPLY
    return [*chat, {"role": "assistant", "content": reply}]


with gr.Blocks(title="Havn") as app:
    gr.Markdown(
        "# Havn\n"
        "Tell me what you're looking for in Abuja: area, bedrooms and budget.\n\n"
        "*This is a demo. Chats are saved so we can improve Havn, so please don't "
        "share anything private.*"
    )
    # The secret only keeps the id readable across app restarts; the id itself is
    # a random label, not a credential worth protecting at demo stage.
    session_id = gr.BrowserState(None, storage_key="havn-session", secret="havn-demo")
    pending = gr.State("")
    chat = gr.Chatbot(show_label=False, height=560)
    with gr.Row():
        box = gr.Textbox(
            show_label=False, placeholder="e.g. a 1 bedroom flat in Lugbe under 2 million",
            scale=5, autofocus=True,
        )
        send = gr.Button("Send", variant="primary", scale=1)
    start_over = gr.Button("New chat", size="sm")

    app.load(restore, session_id, [chat, session_id])
    start_over.click(new_chat, None, [chat, session_id])
    for trigger in (box.submit, send.click):
        trigger(show_message, [box, chat], [box, chat, pending]).then(
            answer, [pending, chat, session_id], chat
        )


if __name__ == "__main__":
    app.launch()
