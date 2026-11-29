"""Chat evals: scripted conversations through the real agent, scored, kept as Langfuse experiments.

    python -m evals.chat                       # the confirmed cases, as one experiment run
    python -m evals.chat --only 3,7 --all      # these cases, confirmed or not
    python -m evals.chat --name "prompt v2"    # name the run, to find it when comparing

The cases are evals/cases/chat.json, committed. Each run first copies them to
the Langfuse dataset `havn-chat` (items upserted by case id, so the dataset is
never out of date), then runs them as an experiment there: every run keeps its
traces and scores, and runs are compared side by side in Langfuse's UI. Only
confirmed cases run unless --all, because a label nobody checked cannot say
whether the agent was right.

Each turn goes through the real run_agent with an `eval-` session id, so the
history replay, the shown-homes note and the cards are all under test. Eval
rows in messages, tool_call_log and model_call_log carry that prefix.

Two scores per case:

    checks   share of code checks passed; the comment lists each failure.
    judge    share of judge questions answered yes by GROQ_JUDGE_MODEL, which
             sees the chat so far, the turn's tool results and the reply.

The checks a turn's `expect` can hold:

    search, details, area_profile
             arguments of a search_properties / get_property_details /
             get_area_profile call that turn; passes if any one call matches
             every field. A plain value must equal (lists in any order), null
             means unset, [] means empty; or the comparators of evals/run.py
             (one_of, not, must_include, must_not_include).
    shown    refs with a card in the reply (after ensure_cards). A plain list
             is the exact set; or must_include / must_not_include.
    tools    names of the tools called that turn: must_include / must_not_include.
    reply    the reply's text, cards left out: must_mention / must_not_mention,
             case-insensitive.
    judge    yes/no questions for the judge.

"$shown_turn_1" stands for the refs shown in turn 1, "$shown_turn_1[2]" for the
second of them.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import uuid
from itertools import zip_longest
from pathlib import Path
from typing import Any

from langfuse import get_client as get_langfuse
from pydantic import BaseModel
from sqlalchemy import func, select

from evals.run import _norm, check
from havn import agent
from havn.cards import MARKER
from havn.config import GROQ_AGENT_MODEL, GROQ_JUDGE_MODEL
from havn.db import session_scope
from havn.llm.groq_client import structured_call
from havn.models import Property

CASES = Path(__file__).parent / "cases" / "chat.json"
DATASET = "havn-chat"
TOOL_ARGUMENTS = {"search": "search_properties", "details": "get_property_details",
                  "area_profile": "get_area_profile"}
REF_FIELDS = {"ref", "like_ref", "exclude_refs"}
_REF = re.compile(r"^#?[Hh]?(\d+)$")
_PLACEHOLDER = re.compile(r"^\$shown_turn_(\d+)(?:\[(\d+)\])?$")


# --- running a case ----------------------------------------------------------

_calls: list[dict] = []  # this turn's tool calls; cases run one at a time


def _recording(execute):
    def wrapper(name: str, raw_arguments: str, *, session_id: str) -> str:
        result = execute(name, raw_arguments, session_id=session_id)
        try:
            arguments = json.loads(raw_arguments or "{}")
        except json.JSONDecodeError:
            arguments = raw_arguments
        _calls.append({"name": name, "arguments": arguments, "result": json.loads(result)})
        return result
    return wrapper


def task(*, item, **_) -> dict:
    """Play the case's renter messages, one turn at a time, in a fresh session."""
    session_id = f"eval-{uuid.uuid4().hex[:12]}"
    turns = []
    for text in item.input["turns"]:
        _calls.clear()
        try:
            reply = agent.run_agent(session_id, text)
        except Exception as exc:  # noqa: BLE001 -- a failed turn ends the case, scored as such
            turns.append({"user": text, "error": repr(exc)[:300], "tools": list(_calls)})
            break
        shown = [f"H{int(code)}" for code in dict.fromkeys(MARKER.findall(reply))]
        turns.append({"user": text, "reply": reply, "shown": shown, "tools": list(_calls)})
    return {"session_id": session_id, "turns": turns}


# --- code checks -------------------------------------------------------------

def _ref(value: Any) -> Any:
    if isinstance(value, list):
        return [_ref(v) for v in value]
    match = isinstance(value, str) and _REF.match(value.strip())
    return f"H{int(match.group(1))}" if match else value


def _resolve(value: Any, turns: list[dict]) -> Any:
    """Swap "$shown_turn_N" placeholders for what that turn showed."""
    if isinstance(value, dict):
        return {key: _resolve(v, turns) for key, v in value.items()}
    if isinstance(value, list):
        out: list = []
        for v in value:
            resolved = _resolve(v, turns)
            out.extend(resolved) if isinstance(v, str) and isinstance(resolved, list) else out.append(resolved)
        return out
    match = isinstance(value, str) and _PLACEHOLDER.match(value)
    if not match:
        return value
    turn = int(match.group(1))
    shown = turns[turn - 1].get("shown", []) if turn <= len(turns) else []
    if match.group(2) is None:
        return shown
    position = int(match.group(2))
    return shown[position - 1] if position <= len(shown) else None


def _mismatches(expected: dict, arguments: Any) -> list[str]:
    arguments = arguments if isinstance(arguments, dict) else {}
    bad = []
    for field, want in expected.items():
        have = arguments.get(field)
        if field in REF_FIELDS:
            have = _ref(have)
        if want in (None, []) and have in (None, []):
            continue
        if not check(want, have, free_text=False):
            bad.append(f"{field}={have!r}")
    return bad


def _call_check(tool: str, expected: dict, turn: dict) -> tuple[bool, str]:
    calls = [c for c in turn["tools"] if c["name"] == tool]
    if not calls:
        return False, f"no {tool} call"
    misses = [_mismatches(expected, c["arguments"]) for c in calls]
    if any(not miss for miss in misses):
        return True, ""
    return False, " | ".join(", ".join(miss) for miss in misses)


def _turn_checks(expect: dict, turn: dict | None) -> list[tuple[str, bool, str]]:
    if turn is None:
        return [("ran", False, "not reached")]
    if "error" in turn:
        return [("ran", False, turn["error"])]
    results = []
    for key, want in expect.items():
        if key == "judge":
            continue
        if key in TOOL_ARGUMENTS:
            results.append((key, *_call_check(TOOL_ARGUMENTS[key], want, turn)))
        elif key == "shown":
            results.append((key, check(want, turn["shown"], free_text=False), f"shown {turn['shown']}"))
        elif key == "tools":
            names = [c["name"] for c in turn["tools"]]
            results.append((key, check(want, names, free_text=False), f"called {names}"))
        elif key == "reply":
            text = _norm(MARKER.sub(" ", turn["reply"]))
            missing = [w for w in want.get("must_mention", []) if _norm(w) not in text]
            banned = [w for w in want.get("must_not_mention", []) if _norm(w) in text]
            results.append((key, not missing and not banned, f"missing {missing}, has {banned}"))
        else:
            raise ValueError(f"Unknown check {key!r}")
    return results


def code_checks(*, output, expected_output, **_) -> dict | list:
    results = []
    for n, (expect, turn) in enumerate(zip_longest(expected_output["turns"], output["turns"]), 1):
        expect = _resolve(expect or {}, output["turns"])
        if expect or (turn and "error" in turn):
            results += [(f"turn {n} {label}", ok, detail) for label, ok, detail in _turn_checks(expect, turn)]
    if not results:
        return []
    failed = [f"{label}: {detail}" for label, ok, detail in results if not ok]
    return {"name": "checks", "value": (len(results) - len(failed)) / len(results),
            "comment": "\n".join(failed) or f"all {len(results)} passed"}


# --- the judge ---------------------------------------------------------------

JUDGE_PROMPT = """You check one turn of a rental-search assistant's chat against yes/no questions.

You get the chat so far, the renter's new message, the results of the tools the
assistant called this turn (the only facts it had), and its reply. In a reply,
[[H14]] stands for a card that code built from the tool result for H14: the
renter sees that card there, with its title, rent, fees, video and summary.

Answer each question only from what is in front of you. Answer yes only if the
reply clearly does what the question asks. One answer per question, in order,
each with a one-sentence reason."""


class Answer(BaseModel):
    question: int
    yes: bool
    reason: str


class Verdict(BaseModel):
    answers: list[Answer]


def _ask_judge(earlier: list[dict], turn: dict, questions: list[str]) -> list[Answer]:
    chat = "\n".join(f"Renter: {t['user']}\nAssistant: {t.get('reply', '')}" for t in earlier) or "(none)"
    tools = json.dumps([{"tool": c["name"], "arguments": c["arguments"], "result": c["result"]}
                        for c in turn["tools"]], ensure_ascii=False, default=str)
    asked = "\n".join(f"{i}. {q}" for i, q in enumerate(questions, 1))
    content = (f"Chat so far:\n{chat}\n\nRenter's new message: {turn['user']}\n\n"
               f"Tool calls this turn:\n{tools}\n\nReply:\n{turn['reply']}\n\nQuestions:\n{asked}")
    verdict = structured_call([{"role": "system", "content": JUDGE_PROMPT}, {"role": "user", "content": content}],
                              Verdict, model=GROQ_JUDGE_MODEL)
    return verdict.answers


def judge(*, output, expected_output, **_) -> dict | list:
    yes, asked, notes = 0, 0, []
    turns = output["turns"]
    for n, expect in enumerate(expected_output["turns"], 1):
        questions = (expect or {}).get("judge") or []
        if not questions:
            continue
        asked += len(questions)
        turn = turns[n - 1] if n <= len(turns) else None
        if turn is None or "error" in turn:
            notes.append(f"turn {n}: not reached, {len(questions)} question(s) count as no")
            continue
        answers = _ask_judge(turns[:n - 1], turn, questions)
        for question, answer in zip_longest(questions, answers[:len(questions)]):
            if answer and answer.yes:
                yes += 1
            else:
                notes.append(f"turn {n}: {question} -- {answer.reason if answer else 'no answer'}")
    if not asked:
        return []
    return {"name": "judge", "value": yes / asked, "comment": "\n".join(notes) or f"all {asked} yes"}


# --- the run -----------------------------------------------------------------

def _sync_dataset(cases: list[dict]) -> dict[int, Any]:
    """Copy every case to the Langfuse dataset; returns the items by case id."""
    langfuse = get_langfuse()
    try:
        langfuse.get_dataset(DATASET)
    except Exception:  # noqa: BLE001 -- not created yet
        langfuse.create_dataset(name=DATASET, description="Havn chat eval cases (evals/cases/chat.json)")
    return {
        case["id"]: langfuse.create_dataset_item(
            dataset_name=DATASET, id=f"{DATASET}-{case['id']}",
            input={"turns": [t["user"] for t in case["turns"]]},
            expected_output={"turns": [t["expect"] for t in case["turns"]]},
            metadata={"case": case["id"], "name": case["name"], "why": case["why"], "confirmed": case["confirmed"]},
        )
        for case in cases
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--only", help="comma-separated case ids")
    parser.add_argument("--all", action="store_true", help="include cases not yet confirmed")
    parser.add_argument("--name", help="a name for this run")
    args = parser.parse_args(argv)

    cases = json.loads(CASES.read_text(encoding="utf-8"))["cases"]
    only = {int(i) for i in args.only.split(",")} if args.only else None
    chosen = [c for c in cases if (args.all or c["confirmed"]) and (only is None or c["id"] in only)]
    if not chosen:
        print("No cases to run: none are confirmed yet. Use --all to run unconfirmed ones.")
        return 1

    items = _sync_dataset(cases)
    with session_scope() as session:
        listings = session.execute(select(func.count()).select_from(Property)).scalar_one()
    agent.TRACE_ATTRIBUTES = {}
    agent.execute_tool_call = _recording(agent.execute_tool_call)

    result = get_langfuse().run_experiment(
        name="havn chat", run_name=args.name, data=[items[c["id"]] for c in chosen],
        task=task, evaluators=[code_checks, judge], max_concurrency=1,
        metadata={
            "agent_model": GROQ_AGENT_MODEL, "judge_model": GROQ_JUDGE_MODEL,
            "system_prompt": hashlib.sha256(agent.SYSTEM_PROMPT.encode()).hexdigest()[:8],
            "listings": str(listings),
            "cases": ",".join(str(c["id"]) for c in chosen),
            "includes_unconfirmed": str(any(not c["confirmed"] for c in chosen)),
        },
    )
    print(result.format())
    get_langfuse().flush()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
