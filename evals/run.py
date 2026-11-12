"""Eval runner for the two model-driven ingestion steps.

    python -m evals.run extraction                  # call the model on every case, record, report
    python -m evals.run media --only 1,6 --repeat 3
    python -m evals.run media --resolution medium --thinking medium
    python -m evals.run extraction --report         # no calls: re-score what is recorded
    python -m evals.run media --init 10             # start a case for listings/10
    python -m evals.run media --prefill 10          # copy its latest output into `expected`

One case file per listing per suite, under evals/cases/<suite>/<listing>.json:

    inputs     what the model is given. Written by this script, refreshed on
               every run, so it always matches what the next run will see.
    confirmed  true once a human has checked EVERY expected field against the
               source. Only confirmed cases count toward the score; the rest
               are reported but not counted. All or nothing, on purpose: a
               half-checked case is where a model's mistake becomes "truth".
    expected   the ground truth, written by hand. A field left out is not
               scored; null means the model must return null.
    observed   every run so far, appended by this script and never rewritten:
               run id, model, prompt hash, settings, a hash of the inputs, and
               the model's raw output.

Scores are never stored. Each report compares every recorded output with the
CURRENT `expected`, so correcting a label re-scores the whole history for free.

Extraction inputs are the listing's message plus the speech and on-screen text
from the media case's `expected` -- the correct transcript, not Gemini's -- and
only once that media case is confirmed. Extraction is then tested on its own,
without inheriting transcription mistakes.

Every prompt version is saved as evals/prompts/<suite>/<hash>.txt, so any
recorded result can be traced to the exact prompt that produced it.

How `expected` values are compared:

    plain value      numbers within 0.5%; free-text fields fuzzily; everything
                     else exactly. A list compares as a multiset.
    {"one_of": [..]}                 any of these values
    {"not": v}                       anything but this value
    {"must_include": [..]}           list contains each of these
    {"must_not_include": [..]}       list contains none of these
    {"must_mention": [..]}           text (or list of texts) contains each word
    {"must_not_mention": [..]}       text (or list of texts) contains none

Media cases can also check fields derived from the output: `room_types` (the
room types, one per room), `concerns` (every concern, as "issue: evidence")
and `clear_concerns` (only those with certainty "clear").
"""
from __future__ import annotations

import argparse
import difflib
import hashlib
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

if not __package__:
    # Run as a plain file (python evals/run.py): put the project root on the path.
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rich.console import Console
from rich.markup import escape
from rich.table import Table

from havn import media as media_module
from havn.config import GEMINI_MEDIA_MODEL, GROQ_EXTRACTION_MODEL, PROJECT_ROOT
from havn.extract import SYSTEM_PROMPT, extract_from_text
from havn.ingest import load_listing

console = Console()

EVALS_DIR = Path(__file__).resolve().parent
CASES_DIR = EVALS_DIR / "cases"
PROMPTS_DIR = EVALS_DIR / "prompts"
LISTINGS_DIR = PROJECT_ROOT / "listings"

# Agents round, and "1.3m" is 1,300,000 whichever way it is read; anything
# further out than this is a different number.
_NUMBER_TOLERANCE = 0.005
# Two transcriptions of the same speech never match character for character.
_TEXT_SIMILARITY = 0.85

FREE_TEXT = {
    "extraction": {"location_raw", "places", "other_fees_note", "eligibility_notes", "features",
                   "ambiguities", "context_conflicts", "other_notes"},
    "media": {"speech_transcript", "on_screen_text", "newness_evidence",
              "media_consistency", "summary", "concerns", "clear_concerns"},
}


# --- case files -------------------------------------------------------------

def case_path(suite: str, name: str) -> Path:
    return CASES_DIR / suite / f"{name}.json"


def load_case(suite: str, name: str) -> dict:
    return json.loads(case_path(suite, name).read_text(encoding="utf-8"))


def save_case(suite: str, name: str, case: dict) -> None:
    ordered = {key: case[key] for key in ("listing", "confirmed", "_note", "inputs", "expected", "observed")
               if key in case}
    path = case_path(suite, name)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(ordered, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def case_names(suite: str) -> list[str]:
    names = [p.stem for p in (CASES_DIR / suite).glob("*.json")]
    return sorted(names, key=lambda n: (not n.isdigit(), int(n) if n.isdigit() else 0, n))


def _hash(value: Any) -> str:
    text = value if isinstance(value, str) else json.dumps(value, sort_keys=True, ensure_ascii=False)
    return hashlib.sha1(text.encode("utf-8")).hexdigest()[:8]


def _file_fingerprint(path: Path) -> dict:
    return {
        "path": path.relative_to(PROJECT_ROOT).as_posix(),
        "bytes": path.stat().st_size,
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest()[:16],
    }


# --- inputs -----------------------------------------------------------------

def extraction_inputs(name: str) -> dict:
    listing = load_listing(LISTINGS_DIR / name)
    speech = on_screen = source = None
    media_file = case_path("media", name)
    if media_file.exists():
        media_case = json.loads(media_file.read_text(encoding="utf-8"))
        if media_case.get("confirmed"):
            expected = media_case.get("expected", {})
            speech, on_screen = expected.get("speech_transcript"), expected.get("on_screen_text")
            source = f"evals/cases/media/{name}.json expected"
    return {"message": listing.text, "speech": speech, "on_screen_text": on_screen,
            "context_source": source}


def media_inputs(name: str) -> dict:
    listing = load_listing(LISTINGS_DIR / name)
    photos = listing.photos[: media_module.MAX_PHOTOS]
    return {
        "videos": [_file_fingerprint(p) for p in listing.videos],
        "photos": [_file_fingerprint(p) for p in photos],
    }


# --- running ----------------------------------------------------------------

def run_extraction(inputs: dict, _: argparse.Namespace) -> dict:
    return extract_from_text(
        inputs["message"], speech=inputs["speech"], on_screen_text=inputs["on_screen_text"]
    ).model_dump()


def run_media(inputs: dict, args: argparse.Namespace) -> dict:
    return media_module.analyze_media(
        [PROJECT_ROOT / v["path"] for v in inputs["videos"]],
        [PROJECT_ROOT / p["path"] for p in inputs["photos"]],
        model=args.model or GEMINI_MEDIA_MODEL,
        resolution=args.resolution,
        thinking=args.thinking,
    ).model_dump()


def extraction_config(_: argparse.Namespace) -> tuple[dict, str]:
    return {"model": GROQ_EXTRACTION_MODEL}, SYSTEM_PROMPT


def media_config(args: argparse.Namespace) -> tuple[dict, str]:
    return {"model": args.model or GEMINI_MEDIA_MODEL, "resolution": args.resolution,
            "thinking": args.thinking}, media_module.PROMPT


SUITES: dict[str, tuple[Callable, Callable, Callable]] = {
    "extraction": (extraction_inputs, run_extraction, extraction_config),
    "media": (media_inputs, run_media, media_config),
}


# --- scoring ----------------------------------------------------------------

def _derived(suite: str, output: dict) -> dict:
    if suite != "media":
        return output
    rooms = output.get("rooms") or []
    concerns = [c for r in rooms for c in r.get("concerns", [])] + list(output.get("unit_concerns") or [])
    return {
        **output,
        "room_types": [r.get("room_type") for r in rooms],
        "concerns": [f"{c.get('issue')}: {c.get('evidence')}" for c in concerns],
        "clear_concerns": [f"{c.get('issue')}: {c.get('evidence')}" for c in concerns
                           if c.get("certainty") == "clear"],
    }


def _norm(text: Any) -> str:
    return " ".join(str(text).lower().split())


def _similar(a: Any, b: Any) -> bool:
    return difflib.SequenceMatcher(None, _norm(a), _norm(b)).ratio() >= _TEXT_SIMILARITY


def _same(expected: Any, actual: Any, free_text: bool) -> bool:
    if expected is None or actual is None:
        return expected is None and actual is None
    if isinstance(expected, bool) or isinstance(actual, bool):
        return expected is actual
    if isinstance(expected, (int, float)) and isinstance(actual, (int, float)):
        return abs(actual - expected) <= _NUMBER_TOLERANCE * max(abs(expected), 1)
    if isinstance(expected, list) and isinstance(actual, list):
        if len(expected) != len(actual):
            return False
        if free_text:
            remaining = list(actual)
            for item in expected:
                match = next((a for a in remaining if _similar(item, a)), None)
                if match is None:
                    return False
                remaining.remove(match)
            return True
        return sorted(map(str, expected)) == sorted(map(str, actual))
    if free_text and isinstance(expected, str) and isinstance(actual, str):
        return _similar(expected, actual)
    return expected == actual


def _text_of(actual: Any) -> str:
    if isinstance(actual, list):
        return _norm(" | ".join(map(str, actual)))
    return _norm(actual) if actual is not None else ""


def check(expected: Any, actual: Any, free_text: bool) -> bool:
    if not isinstance(expected, dict):
        return _same(expected, actual, free_text)
    passed = True
    if "one_of" in expected:
        passed &= any(_same(v, actual, free_text) for v in expected["one_of"])
    if "not" in expected:
        passed &= not _same(expected["not"], actual, free_text)
    if "must_include" in expected:
        passed &= all(v in (actual or []) for v in expected["must_include"])
    if "must_not_include" in expected:
        passed &= not any(v in (actual or []) for v in expected["must_not_include"])
    if "must_mention" in expected:
        passed &= all(_norm(w) in _text_of(actual) for w in expected["must_mention"])
    if "must_not_mention" in expected:
        passed &= not any(_norm(w) in _text_of(actual) for w in expected["must_not_mention"])
    return passed


def score(suite: str, case: dict, output: dict) -> dict[str, bool]:
    derived = _derived(suite, output)
    return {
        field: check(value, derived.get(field), field in FREE_TEXT[suite])
        for field, value in case.get("expected", {}).items()
    }


# --- reporting --------------------------------------------------------------

def _short(value: Any, width: int = 70) -> str:
    text = json.dumps(value, ensure_ascii=False) if not isinstance(value, str) else value
    return escape(text if len(text) <= width else text[: width - 3] + "...")


def report(suite: str, names: list[str], last: int) -> int:
    """Per case, the fields that failed in any of the last runs; then a total per run."""
    per_run: dict[str, list[int]] = {}       # run_id -> [passed, total] over confirmed cases
    run_prompts: dict[str, str] = {}
    unconfirmed: list[str] = []
    failing_latest = 0
    any_failure = False

    for name in names:
        case = load_case(suite, name)
        if not case.get("confirmed"):
            unconfirmed.append(name)
        current_inputs = _hash(case.get("inputs"))
        runs = [o for o in case.get("observed", []) if "output" in o][-last:]
        if not runs or not case.get("expected"):
            continue

        results = [score(suite, case, o["output"]) for o in runs]
        if case.get("confirmed"):
            for o, result in zip(runs, results):
                tally = per_run.setdefault(o["run_id"], [0, 0])
                tally[0] += sum(result.values())
                tally[1] += len(result)
                run_prompts[o["run_id"]] = o.get("prompt_hash", "?")
            failing_latest += sum(not ok for ok in results[-1].values())

        bad_fields = [f for f in case["expected"] if any(not r[f] for r in results)]
        if not bad_fields:
            continue
        any_failure = True
        status = "confirmed" if case.get("confirmed") else "[yellow]unconfirmed, not counted[/]"
        table = Table(title=f"{suite} {name} ({status})", title_justify="left")
        table.add_column("field")
        for o in runs:
            stale = "*" if o.get("inputs_hash") != current_inputs else ""
            table.add_column(f"{o['run_id']}{stale}", justify="center")
        table.add_column("expected -> latest output")
        latest = _derived(suite, runs[-1]["output"])
        for field in bad_fields:
            # ASCII, not check marks: the Windows console's codepage cannot print them.
            marks = ["[green]ok[/]" if r[field] else "[red]X[/]" for r in results]
            detail = f"{_short(case['expected'][field], 40)} -> {_short(latest.get(field), 60)}"
            table.add_row(field, *marks, detail)
        console.print(table)

    if not any_failure:
        console.print(f"[green]{suite}: every field passed in every one of the last {last} run(s) "
                      "of every case, so there is no per-listing table to show.[/]")

    if per_run:
        table = Table(title=f"{suite}: confirmed cases, per run", title_justify="left")
        for column in ("run", "prompt", "passed"):
            table.add_column(column)
        for run_id in sorted(per_run)[-last:]:
            ok, total = per_run[run_id]
            colour = "green" if ok == total else "red"
            table.add_row(run_id, run_prompts[run_id], f"[{colour}]{ok}/{total}[/]")
        console.print(table)
    else:
        console.print(f"[yellow]{suite}: no confirmed case with a recorded run to score.[/]")
    if unconfirmed:
        console.print(f"[dim]unconfirmed (shown, not counted): {', '.join(unconfirmed)}[/]")
    console.print("[dim]* = run on different inputs from the case's current ones[/]")
    return 1 if failing_latest else 0


# --- entrypoint -------------------------------------------------------------

def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run and score Havn's ingestion evals")
    parser.add_argument("suite", choices=sorted(SUITES))
    parser.add_argument("--only", help="Comma-separated listing names, e.g. 1,6")
    parser.add_argument("--repeat", type=int, default=1, help="Runs per case")
    parser.add_argument("--report", action="store_true", help="Score what is recorded; call nothing")
    parser.add_argument("--last", type=int, default=5, help="How many recent runs to report")
    parser.add_argument("--init", metavar="LISTING", help="Create a case file for listings/<LISTING>")
    parser.add_argument("--prefill", metavar="LISTING",
                        help="Copy an unconfirmed case's latest output into its expected")
    parser.add_argument("--model", help="Media suite: override the Gemini model")
    parser.add_argument("--resolution", default=media_module.DEFAULT_RESOLUTION,
                        choices=["low", "medium", "high"])
    parser.add_argument("--thinking", default=media_module.DEFAULT_THINKING,
                        choices=["minimal", "low", "medium", "high"])
    parser.add_argument("--workers", type=int, default=1,
                        help="Parallel calls. Groq's free tier allows ~1,000 output tokens a minute.")
    args = parser.parse_args(argv)
    suite = args.suite
    make_inputs, runner, describe = SUITES[suite]

    if args.init:
        if case_path(suite, args.init).exists():
            console.print(f"[red]{case_path(suite, args.init)} already exists[/]")
            return 1
        save_case(suite, args.init, {"listing": f"listings/{args.init}", "confirmed": False,
                                     "inputs": make_inputs(args.init), "expected": {}, "observed": []})
        console.print(f"created {case_path(suite, args.init)}")
        return 0

    if args.prefill:
        case = load_case(suite, args.prefill)
        runs = [o for o in case.get("observed", []) if "output" in o]
        if case.get("confirmed") or not runs:
            console.print("[red]Only an unconfirmed case with a recorded run can be prefilled.[/]")
            return 1
        case["expected"] = {**runs[-1]["output"], **case.get("expected", {})}
        save_case(suite, args.prefill, case)
        console.print(f"prefilled from run {runs[-1]['run_id']}; check every field, then set confirmed")
        return 0

    names = case_names(suite)
    if args.only:
        wanted = set(args.only.split(","))
        names = [n for n in names if n in wanted]

    if not args.report:
        config, prompt = describe(args)
        prompt_hash = _hash(prompt)
        prompt_file = PROMPTS_DIR / suite / f"{prompt_hash}.txt"
        if not prompt_file.exists():
            prompt_file.parent.mkdir(parents=True, exist_ok=True)
            prompt_file.write_text(prompt, encoding="utf-8")

        run_id = f"{datetime.now():%Y-%m-%d %H:%M:%S}"
        inputs = {name: make_inputs(name) for name in names}
        jobs = [(n, a) for n in names for a in range(args.repeat)]
        console.print(f"[dim]{suite} run {run_id}: {len(jobs)} call(s), prompt {prompt_hash}, {config}[/]")

        def job(item: tuple[str, int]) -> tuple[str, dict]:
            name, _ = item
            started = time.perf_counter()
            entry: dict = {"run_id": run_id, "at": datetime.now().isoformat(timespec="seconds"),
                           "prompt_hash": prompt_hash, **config, "inputs_hash": _hash(inputs[name])}
            try:
                entry["output"] = runner(inputs[name], args)
            except Exception as exc:
                entry["error"] = f"{type(exc).__name__}: {exc}"
            entry["seconds"] = round(time.perf_counter() - started, 1)
            return name, entry

        recorded: dict[str, list[dict]] = {}
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            for name, entry in pool.map(job, jobs):
                status = "[red]error[/]" if "error" in entry else "ok"
                console.print(f"  [dim]{name}: {status} in {entry['seconds']}s[/]")
                if "error" in entry:
                    console.print(f"    [red]{escape(entry['error'][:300])}[/]")
                recorded.setdefault(name, []).append(entry)

        # Written once, after the calls, so a crash mid-run leaves no half-written case.
        for name, entries in recorded.items():
            case = load_case(suite, name)
            case["inputs"] = inputs[name]
            case.setdefault("observed", []).extend(entries)
            save_case(suite, name, case)

    return report(suite, names, args.last)


if __name__ == "__main__":
    sys.exit(main())
