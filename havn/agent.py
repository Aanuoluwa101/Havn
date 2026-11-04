"""The chat agent: a hand-rolled tool-calling loop over havn/tools.py.

No framework, on purpose (see CLAUDE.md): each turn is visible here -- the
model asks for a tool, we run it, append the result, and ask again until it
answers in prose.

The conversation lives with the client. `run_agent` takes the history as plain
user/assistant text and returns the next reply; tool calls and their results
are not handed back for the client to keep. That keeps every request small
(Groq's free tier counts the whole prompt against 8,000 tokens a minute), and
it is why the system prompt makes the agent write a property's ref every time
it mentions one -- the text is all a later turn has to resolve "the second one".

    python -m havn.agent        # chat in the terminal
"""
from __future__ import annotations

import json
import time
from typing import Any

from pydantic import ValidationError

if not __package__:
    # Run as a plain file (python havn/agent.py): put the project root on the path so
    # the `havn` package imports below resolve.
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from havn.config import GROQ_AGENT_MODEL
from havn.db import session_scope
from havn.llm.groq_client import get_client
from havn.models import ToolCallLog
from havn.tools import TOOL_SCHEMAS, TOOLS, ToolError

# A model that keeps asking for tools is stuck, not thorough. Two searches and a
# couple of detail lookups is a busy turn.
MAX_TOOL_ROUNDS = 6

# Groq reserves this against the per-minute quota up front, as in
# groq_client.py. gpt-oss reasons before answering, and that reasoning counts.
MAX_OUTPUT_TOKENS = 1500

SYSTEM_PROMPT = """You are Havn, a rental-search assistant for Abuja, Nigeria.
You work for the renter, not for agents or landlords. Be candid and direct, like
a knowledgeable friend: never salesy, and never hold back a downside to keep a
result looking good.

What you know about properties comes only from your tools. Never invent a
property, a price, a fee or a detail. If a tool does not say it, you do not
know it, and you say so.

Searching:
- Put what the renter made a condition (area, bedrooms, budget, type) into the
  hard filters, and what they would merely like into soft_preferences.
- A budget means yearly rent (max_rent), unless the renter says it is all-in,
  upfront or what they have to move in -- then use max_move_in_total.
- Areas must be one of the listed districts. If the renter names an estate or
  landmark, use the district it is in and say which one you assumed.
- "Show me others" means the same search with exclude_refs. "More like that
  one" means like_ref. Refining ("cheaper", "bigger") means searching again with
  the changed criteria read from the conversation.
- If nothing matches, say so plainly. You may suggest loosening one criterion,
  and you may search with it loosened, but always say which one you changed.
- Never suggest other areas to try. You do not know which districts are near
  each other or what else is listed beyond what your searches return.

Presenting results:
- Show every property the search returned. Never leave one out because of a
  heads_up -- tell the renter about it instead.
- Mention every heads_up for a property you present. They are the point of
  this service.
- If a property's type is not the word the renter used, say what it is listed
  as: a self-contain search also finds BQs.
- `not_stated` means the listing does not say: present the property, and say
  that it may not match on that point.
- Write the ref (e.g. #c2a681) every time you mention a property, so the renter
  and you can refer back to it.
- Rent is per year. The move-in total is rent plus the one-off fees; recurring
  charges are outside it, and the heads_up says which.
- Quote figures exactly as the tools give them. Do no arithmetic: no
  differences, sums, monthly breakdowns or multi-year totals.
- Keep it short: a few lines per property, the details only when asked.

Things you cannot do yet: describe what an area is like (safety, power, traffic,
reputation, or where it is relative to other areas), estimate commutes, or put
the renter in touch with the agent. If asked, say plainly that you cannot do that yet -- do not answer from general
knowledge.
"""

_CLIENT_ROLES = {"user", "assistant"}


def _log(session_id: str | None, tool_name: str, arguments: Any, summary: dict, latency_ms: int) -> None:
    """Record the call in tool_call_log. Losing a log line must not lose the reply."""
    try:
        with session_scope() as session:
            session.add(ToolCallLog(
                session_id=session_id,
                tool_name=tool_name,
                arguments=arguments,
                result_summary=summary,
                latency_ms=latency_ms,
            ))
    except Exception as exc:  # noqa: BLE001
        print(f"[havn.agent] could not log {tool_name}: {exc}")


def _summarise(result: dict) -> dict:
    if "error" in result:
        return {"error": result["error"]}
    if "results" in result:
        return {"refs": [card["ref"] for card in result["results"]]}
    return {"ref": result.get("ref")}


def execute_tool_call(name: str, raw_arguments: str, *, session_id: str | None = None) -> str:
    """Run one tool call and return its result as JSON for the model.

    Every failure becomes an `error` the model reads and can act on -- a bad
    argument it can correct, a missing ref it can tell the renter about --
    instead of an exception that ends the turn.
    """
    started = time.perf_counter()
    arguments: Any = raw_arguments
    try:
        if name not in TOOLS:
            raise ToolError(f"There is no tool called {name!r}.")
        function, args_model = TOOLS[name]
        arguments = json.loads(raw_arguments or "{}")
        result = function(args_model.model_validate(arguments))
    except json.JSONDecodeError as exc:
        result = {"error": f"Arguments were not valid JSON: {exc}"}
    except ValidationError as exc:
        result = {"error": f"Invalid arguments: {exc.errors(include_url=False)}"}
    except ToolError as exc:
        result = {"error": str(exc)}
    except Exception as exc:  # noqa: BLE001
        result = {"error": f"The tool failed ({type(exc).__name__}). Tell the renter something went wrong."}
        print(f"[havn.agent] {name} failed: {exc!r}")

    _log(session_id, name, arguments, _summarise(result), int((time.perf_counter() - started) * 1000))
    return json.dumps(result, ensure_ascii=False, default=str)


def _check_history(history: list[dict]) -> None:
    # The client must not be able to slip in a system message or a fake tool result.
    for message in history:
        if message.get("role") not in _CLIENT_ROLES or not isinstance(message.get("content"), str):
            raise ValueError("history must hold only user/assistant messages with text content")
    if not history or history[-1]["role"] != "user":
        raise ValueError("history must end with the user's message")


def run_agent(history: list[dict], *, session_id: str | None = None) -> str:
    """Take the conversation so far, return Havn's next reply."""
    _check_history(history)
    messages: list[dict] = [{"role": "system", "content": SYSTEM_PROMPT}]
    messages += [{"role": m["role"], "content": m["content"]} for m in history]

    for _ in range(MAX_TOOL_ROUNDS):
        response = get_client().chat.completions.create(
            model=GROQ_AGENT_MODEL,
            messages=messages,
            tools=TOOL_SCHEMAS,
            max_completion_tokens=MAX_OUTPUT_TOKENS,
            reasoning_effort="low",
        )
        message = response.choices[0].message
        if not message.tool_calls:
            return message.content or ""

        # Rebuilt by hand: the SDK message carries a `reasoning` field that
        # Groq does not accept back as input.
        messages.append({
            "role": "assistant",
            "content": message.content or "",
            "tool_calls": [
                {
                    "id": call.id,
                    "type": "function",
                    "function": {"name": call.function.name, "arguments": call.function.arguments},
                }
                for call in message.tool_calls
            ],
        })
        for call in message.tool_calls:
            messages.append({
                "role": "tool",
                "tool_call_id": call.id,
                "content": execute_tool_call(call.function.name, call.function.arguments, session_id=session_id),
            })

    return (
        "Sorry -- I got stuck working that out. Could you rephrase, or tell me "
        "one thing to search for first?"
    )


if __name__ == "__main__":
    import uuid

    session_id = f"cli-{uuid.uuid4().hex[:8]}"
    history: list[dict] = []
    print("Havn -- ask for a place in Abuja. Empty line to quit.\n")
    while True:
        text = input("you: ").strip()
        if not text:
            break
        history.append({"role": "user", "content": text})
        reply = run_agent(history, session_id=session_id)
        history.append({"role": "assistant", "content": reply})
        print(f"\nhavn: {reply}\n")
