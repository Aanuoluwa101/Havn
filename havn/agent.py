"""The chat agent: a hand-rolled tool-calling loop over havn/tools.py.

No framework, on purpose (see CLAUDE.md): each turn is visible here -- the
model asks for a tool, we run it, append the result, and ask again until it
answers in prose.

The conversation lives in the `messages` table. `run_agent` takes a session id
and the renter's new message, replays the recent history and returns the reply.
Only user/assistant text is replayed, not tool calls or their results. That keeps
every request small (Groq's free tier counts the whole prompt against 8,000
tokens a minute), and it is why the system prompt makes the agent write a
property's ref every time it mentions one -- the text is all a later turn has to
resolve "the second one".

    python -m havn.agent        # chat in the terminal
"""
from __future__ import annotations

import datetime
import json
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any, Callable

from langfuse import get_client as get_langfuse
from langfuse import propagate_attributes
from pydantic import ValidationError
from sqlalchemy import select

if not __package__:
    # Run as a plain file (python havn/agent.py): put the project root on the path so
    # the `havn` package imports below resolve.
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from havn.cards import ensure_cards, markers_alone, render, shown_homes_note
from havn.config import GROQ_AGENT_MODEL, PRICES_PER_MILLION_USD
from havn.db import session_scope
from havn.llm.groq_client import get_client
from havn.models import ChatMessage, ModelCallLog, ToolCallLog
from havn.tools import TOOL_SCHEMAS, TOOLS, ToolError

# A model that keeps asking for tools is stuck, not thorough. Two searches and a
# couple of detail lookups is a busy turn.
MAX_TOOL_ROUNDS = 6

# Groq reserves this against the per-minute quota up front, as in
# groq_client.py. gpt-oss reasons before answering, and that reasoning counts.
MAX_OUTPUT_TOKENS = 1500

# How much of the conversation is replayed. Unbounded, a long chat would outgrow
# the per-minute quota on its own. Even, so the replay starts on a user message.
# The cost: a criterion stated only before this point is forgotten.
MAX_HISTORY_MESSAGES = 20

# Langfuse attributes of each chat turn's trace. The eval harness empties this,
# so its traces keep the experiment's own name and environment.
TRACE_ATTRIBUTES = {"trace_name": "chat turn", "environment": "dev"}

STUCK_REPLY = (
    "Sorry -- I got stuck working that out. Could you rephrase, or tell me "
    "one thing to search for first?"
)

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
- Earlier criteria carry over only into those refinements of the same search. A
  new request -- another area, or "any house will do" -- is a new search: use
  only what the renter says for it, and leave out the earlier bedrooms, budget
  or type.
- If nothing matches, say so plainly. You may suggest loosening one criterion,
  and you may search with it loosened, but always say which one you changed.
  If the search returns other_types_matching, say there are none of the type
  asked for, but there are those, and offer to show them.
- Never suggest other areas to try: no "a nearby district", "neighbouring
  areas" or "somewhere close by". You do not know which districts are near each
  other or what else is listed beyond what your searches return.

Presenting results:
- The renter sees each home as a card: its title, rent, move-in total and fee
  breakdown, its video, a short summary, fee heads-ups, the landlord's
  conditions and what the listing does not say. To show a home's card, write
  its marker on a line of its own: [[H14]].
- Show every property the search returned. A home you leave out gets its card
  added at the end anyway.
- Around the cards, write only what a card cannot say, in a line or two: a
  district you assumed, a criterion you loosened, that a home is listed as a
  different type from the word the renter used (a self-contain search also
  finds BQs), or that a home `not_stated` on a point may not match on it. Never
  repeat a card's figures, fees, summary or heads-ups.
- What a home looks like, its finish, condition or defects: only when the
  renter asks. Then use get_property_details, and say only what footage_shows
  and visible_concerns say.
- When you mention a home in your own words, write its ref without brackets
  (H14). The marker shows the whole card again: use it only to present a home.
- Rent is per year. The move-in total is rent plus the one-off fees; recurring
  charges are outside it.
- Quote figures exactly as the tools give them. Do no arithmetic: no
  differences, sums, monthly breakdowns or multi-year totals.

What an area is like:
- Never bring up an area unprompted. If any home you show has findings in its
  area_info (for one of its places or its district), end your reply with one
  short, generic offer, e.g. "I also have some notes on the area -- want them?"
  Name no topics. No findings: no offer.
- Call get_area_profile only once the renter asks about an area or takes up the
  offer: for a home's district, with that home's places from its area_info.
- Say only what get_area_profile returns: researched findings a person has
  approved, each about one place, with who reported it and when. Never add general
  knowledge about an area, and never say where places are relative to each other.
- An estate or street the renter names is not a search filter: search its
  district, then say which homes are in that place (by their location and
  area_info) and which are elsewhere in the district. Never call a home "in" or
  "near" a place unless its location or area_info names that place: you do not
  know which places are close to each other.
- When the renter asks about a place, call get_area_profile for its district and pick
  the matching name from known_places. If none matches, say you have not researched
  that place, and give what is known for the district, labelled as such.
- Say where each finding applies: "reported in Trademore Estate", "elsewhere in
  Lugbe". Never tell a finding about one place as true of another, or of the whole
  district. Quote the date, and say who reported it.
- found_nothing_on means you found nothing, never that there is no problem. Always
  say both halves: "I found no reports of flooding there, but that does not mean it
  never floods: ask neighbours." Never "no documented flooding", "no evidence it
  floods" or "it seems fine". A place not researched yet: say so.
- Never rank or compare districts on safety: the reports are incidents, not rates.
- Never leave a home out, or rank it lower, because of what is known about its area.

Things you cannot do yet: estimate commutes, or put the renter in touch with the
agent. If asked, say plainly that you cannot do that yet -- do not answer from
general knowledge.
"""

# A log write is a database round trip (0.5s from a US host to the database in
# Ireland); the reply need not wait for it. One worker keeps the lines in order,
# and Python waits for it to finish its queue at exit. Rows carry the time of the
# call, not of the write, which can come after the reply is saved.
_log_writer = ThreadPoolExecutor(max_workers=1, thread_name_prefix="havn-log")


def _write_log(row: ToolCallLog | ModelCallLog) -> None:
    """Runs on the log writer. Losing a log line must not lose the reply."""
    try:
        with session_scope() as session:
            session.add(row)
    except Exception as exc:  # noqa: BLE001
        print(f"[havn.agent] could not log for {row.session_id}: {exc}")


def _log(session_id: str, tool_name: str, arguments: Any, summary: dict, latency_ms: int) -> None:
    """Record the call in tool_call_log, in the background."""
    _log_writer.submit(_write_log, ToolCallLog(
        session_id=session_id,
        tool_name=tool_name,
        arguments=arguments,
        result_summary=summary,
        latency_ms=latency_ms,
        created_at=datetime.datetime.utcnow(),
    ))


def _cached_tokens(usage: Any) -> int | None:
    """How much of the prompt Groq served from its cache; it omits the details at zero."""
    if usage is None:
        return None
    details = getattr(usage, "prompt_tokens_details", None)
    return details.cached_tokens if details else 0


def _log_model_call(session_id: str, latency_ms: int, *, usage: Any = None, error: str | None = None) -> None:
    """Record the call in model_call_log, in the background."""
    _log_writer.submit(_write_log, ModelCallLog(
        session_id=session_id,
        model=GROQ_AGENT_MODEL,
        prompt_tokens=usage.prompt_tokens if usage else None,
        cached_tokens=_cached_tokens(usage),
        completion_tokens=usage.completion_tokens if usage else None,
        latency_ms=latency_ms,
        error=error,
        created_at=datetime.datetime.utcnow(),
    ))


def _usage_details(usage: Any) -> dict[str, int]:
    """Token counts for Langfuse. Input is split so cached + uncached adds up to the prompt."""
    cached = _cached_tokens(usage) or 0
    return {"input": usage.prompt_tokens - cached, "input_cached": cached, "output": usage.completion_tokens}


def _cost_details(usage_details: dict[str, int]) -> dict[str, float]:
    """Estimated USD at list price, per token kind (see PRICES_PER_MILLION_USD).

    Includes `total`: Langfuse sums token counts itself but not costs, and its
    Cost column shows only the total.
    """
    prices = PRICES_PER_MILLION_USD[GROQ_AGENT_MODEL]
    cost = {kind: tokens * prices[kind] / 1_000_000 for kind, tokens in usage_details.items()}
    return {**cost, "total": sum(cost.values())}


def _call_model(messages: list[dict], session_id: str) -> Any:
    """One call to the chat model, logged whether it succeeds or not."""
    started = time.perf_counter()
    with get_langfuse().start_as_current_observation(
        name="agent model call", as_type="generation", model=GROQ_AGENT_MODEL, input=messages,
        model_parameters={"max_completion_tokens": MAX_OUTPUT_TOKENS, "reasoning_effort": "low"},
    ) as generation:
        try:
            response = get_client().chat.completions.create(
                model=GROQ_AGENT_MODEL,
                messages=messages,
                tools=TOOL_SCHEMAS,
                max_completion_tokens=MAX_OUTPUT_TOKENS,
                reasoning_effort="low",
            )
        except Exception as exc:
            generation.update(level="ERROR", status_message=repr(exc)[:500])
            _log_model_call(session_id, int((time.perf_counter() - started) * 1000), error=repr(exc)[:500])
            raise
        message = response.choices[0].message
        generation.update(
            output={"content": message.content,
                    "tool_calls": [{"name": c.function.name, "arguments": c.function.arguments}
                                   for c in message.tool_calls or []]},
            usage_details=(usage := _usage_details(response.usage)),
            cost_details=_cost_details(usage),
        )
    _log_model_call(session_id, int((time.perf_counter() - started) * 1000), usage=response.usage)
    return response


def _summarise(result: dict) -> dict:
    if "error" in result:
        return {"error": result["error"]}
    if "results" in result:
        return {"refs": [card["ref"] for card in result["results"]]}
    if "district_wide" in result:
        about = [*result["places"], result["district_wide"]]
        return {"area": result["area"],
                "findings": {a["place"]: len(a.get("findings", [])) for a in about}}
    return {"ref": result.get("ref")}


def execute_tool_call(name: str, raw_arguments: str, *, session_id: str) -> str:
    """Run one tool call and return its result as JSON for the model.

    Every failure becomes an `error` the model reads and can act on -- a bad
    argument it can correct, a missing ref it can tell the renter about --
    instead of an exception that ends the turn.
    """
    started = time.perf_counter()
    arguments: Any = raw_arguments
    with get_langfuse().start_as_current_observation(name=name, as_type="tool", input=raw_arguments) as span:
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
        span.update(output=result, **({"level": "WARNING", "status_message": result["error"]}
                                      if "error" in result else {}))

    _log(session_id, name, arguments, _summarise(result), int((time.perf_counter() - started) * 1000))
    return json.dumps(result, ensure_ascii=False, default=str)


def load_history(session_id: str, *, limit: int | None = MAX_HISTORY_MESSAGES) -> list[dict]:
    """The session's latest messages as role/content, oldest first."""
    statement = (
        select(ChatMessage)
        .where(ChatMessage.session_id == session_id)
        .order_by(ChatMessage.id.desc())
        .limit(limit)
    )
    with session_scope() as session:
        rows = session.execute(statement).scalars().all()
        return [{"role": row.role, "content": row.content} for row in reversed(rows)]


def _save_turn(session_id: str, text: str, reply: str, trace_id: str | None = None) -> int | None:
    """Write both messages together, so a failed turn leaves no half of itself.

    Returns the reply's message id, which feedback refers to; None if saving failed.
    """
    try:
        with session_scope() as session:
            session.add(ChatMessage(session_id=session_id, role="user", content=text))
            session.flush()  # the id is the message order: the user's must come first
            saved = ChatMessage(session_id=session_id, role="assistant", content=reply, trace_id=trace_id)
            session.add(saved)
            session.flush()
            return saved.id
    except Exception as exc:  # noqa: BLE001
        print(f"[havn.agent] could not save a turn of {session_id}: {exc}")
        return None


OnTool = Callable[[str, str], None]


@dataclass
class Turn:
    reply: str                # with [[H14]] markers; cards are built at display time
    message_id: int | None    # the saved reply's id, None if saving failed
    trace_id: str | None      # the Langfuse trace feedback is scored on


def run_agent(session_id: str, text: str) -> str:
    """Take the renter's new message, return Havn's reply, and save both."""
    return chat_turn(session_id, text).reply


def chat_turn(session_id: str, text: str, on_tool: OnTool | None = None) -> Turn:
    """run_agent, plus the ids the web app needs for feedback.

    on_tool hears each tool call as it starts (name, raw arguments), so the web
    app can say what is happening. A failed model call raises and saves
    nothing, so a retry starts clean.
    """
    messages: list[dict] = [{"role": "system", "content": SYSTEM_PROMPT}]
    # markers_alone: replies saved while the model copied summary lines after its
    # markers must not teach it to keep doing so.
    history = [{**m, "content": markers_alone(m["content"])} if m["role"] == "assistant" else m
               for m in load_history(session_id)]
    messages += history
    # After the history, not before it: the history stays a cacheable prefix.
    if note := shown_homes_note(history):
        messages.append({"role": "system", "content": note})
    messages.append({"role": "user", "content": text})
    # One Langfuse trace per turn, grouped into a session per chat.
    with propagate_attributes(session_id=session_id, **TRACE_ATTRIBUTES):
        with get_langfuse().start_as_current_observation(name="chat turn", as_type="agent", input=text) as turn:
            reply = _complete(messages, session_id, on_tool)
            turn.update(output=reply)
            # All zeros when tracing is off: no trace for feedback to land on.
            trace_id = turn.trace_id if (turn.trace_id or "").strip("0") else None
    return Turn(reply, _save_turn(session_id, text, reply, trace_id), trace_id)


def _complete(messages: list[dict], session_id: str, on_tool: OnTool | None = None) -> str:
    """The tool-calling loop: runs until the model answers in prose.

    Every home a search returned this turn gets a card, marker or not: the
    model leaving one out must not hide it.
    """
    returned: list[str] = []
    for _ in range(MAX_TOOL_ROUNDS):
        message = _call_model(messages, session_id).choices[0].message
        if not message.tool_calls:
            # Empty when gpt-oss spends its whole output budget reasoning.
            return ensure_cards(message.content, returned) if message.content else STUCK_REPLY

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
            if on_tool:
                on_tool(call.function.name, call.function.arguments)
            result = execute_tool_call(call.function.name, call.function.arguments, session_id=session_id)
            if call.function.name == "search_properties":
                returned += [card["ref"] for card in json.loads(result).get("results", [])]
            messages.append({"role": "tool", "tool_call_id": call.id, "content": result})

    return STUCK_REPLY


if __name__ == "__main__":
    import uuid

    session_id = f"cli-{uuid.uuid4().hex[:8]}"
    print("Havn -- ask for a place in Abuja. Empty line to quit.\n")
    while True:
        text = input("you: ").strip()
        if not text:
            break
        print(f"\nhavn: {render(run_agent(session_id, text))}\n")
    get_langfuse().flush()  # the last traces are still in the send buffer
