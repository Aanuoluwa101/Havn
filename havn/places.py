"""Named places within a district, and what has been found out about each.

Every district keeps a list of places (`area_profiles.places`), the district
itself included: `[{"name": "Von Road", "searched_on": "2026-11-11"}]`.
`searched_on` is null until the place has been researched, which is what keeps
"searched and found nothing" apart from "never looked". It is per place, not
per topic: a place is researched across every topic in one sitting.

Where places come from: extraction suggests them from the agent's message, the
human picks each at review (an existing spelling, or a new place), and a new one
joins the district's list unresearched when the listing is saved. Research is a
separate step a human approves: a draft in area_research/<area>.json is loaded
with `python -m havn.places load`, only once someone has put their name on it.

Nothing here filters a search. Places only pick which findings to tell a renter.

    python -m havn.places unsearched                       # what needs researching
    python -m havn.places load area_research/lugbe.json     # an approved draft
    python -m havn.places backfill area_research/places_backfill.json
"""
from __future__ import annotations

import argparse
import datetime
import json
import sys
from pathlib import Path
from typing import Any, Iterable

from sqlalchemy import select

if not __package__:
    # Run as a plain file (python havn/places.py): put the project root on the path so
    # the `havn` package imports below resolve.
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from havn.vocab import AREAS

TOPICS: tuple[str, ...] = ("flooding", "power", "roads", "security", "network", "water", "demolition")

# A place last researched longer ago than this is researched again when a new
# listing arrives in it. Findings keep their own dates, which the agent quotes.
REFRESH_AFTER = datetime.timedelta(days=183)


# --- place lists (plain data, no database) -------------------------------------

def _key(name: str) -> str:
    """Case and spacing only. Not fuzzy: telling "trade more" from "Trademore" is the human's call.

    Returns, e.g.:
        _key("  Trademore   Estate ")  -> "trademore estate"
        _key("Von Road")               -> "von road"
        _key("trade more estate")      -> "trade more estate"   (still a different place)

    Used by: every place-name comparison in this file (merge_places, _place_list,
    area_hint, _about, profile_view, known_place_names, add_places, draft_problems,
    load_draft).
    """
    return " ".join(name.lower().split())


def merge_places(existing: list[dict] | None, names: Iterable[str]) -> tuple[list[dict], list[str]]:
    """Add names the list does not have yet, unresearched. Returns (new list, names added).

    Returns, e.g.:
        merge_places([{"name": "Lugbe", "searched_on": "2026-11-11"}], ["Seman Estate", "lugbe"])
        -> ([{"name": "Lugbe", "searched_on": "2026-11-11"},
             {"name": "Seman Estate", "searched_on": None}],
            ["Seman Estate"])

        merge_places(None, ["Von Road", "von  road", ""])
        -> ([{"name": "Von Road", "searched_on": None}], ["Von Road"])

        merge_places([{"name": "Von Road", "searched_on": None}], ["Von Road"])
        -> ([{"name": "Von Road", "searched_on": None}], [])     (nothing new)

    Used by: add_places (so by ingest.persist and backfill); tests/test_places_units.py.
    """
    places = [dict(place) for place in existing or []]
    known = {_key(place["name"]) for place in places}
    added = []
    for name in names:
        name = " ".join((name or "").split())
        if name and _key(name) not in known:
            places.append({"name": name, "searched_on": None})
            known.add(_key(name))
            added.append(name)
    return places, added


def _date(value: Any) -> datetime.date | None:
    """An ISO date string (or a date) as a date; empty means None.

    Returns, e.g.:
        _date("2026-11-11")                 -> datetime.date(2026, 11, 11)
        _date(datetime.date(2026, 5, 6))    -> datetime.date(2026, 5, 6)
        _date(None), _date("")              -> None
        _date("11/11/2026")                 -> raises ValueError

    Used by: needs_research, draft_problems (which turns the ValueError into a problem).
    """
    if not value:
        return None
    return value if isinstance(value, datetime.date) else datetime.date.fromisoformat(str(value))


def needs_research(place: dict, today: datetime.date | None = None) -> bool:
    """True when a place was never researched, or last researched over REFRESH_AFTER ago.

    Returns, e.g. (today = 2026-11-11):
        needs_research({"name": "FHA Lugbe", "searched_on": None})          -> True
        needs_research({"name": "Von Road", "searched_on": "2026-11-11"})   -> False
        needs_research({"name": "Lugbe", "searched_on": "2026-01-01"})      -> True  (314 days)

    Used by: area_hint (adds ", last researched ..."), unsearched (the CLI list);
    tests/test_places_units.py.
    """
    searched = _date(place.get("searched_on"))
    return searched is None or (today or datetime.date.today()) - searched > REFRESH_AFTER


def _approved(profile: Any) -> bool:
    """Whether a person has approved this district's research (curated_at is set).

    Returns, e.g.:
        _approved(None)                                      -> False  (no row yet)
        _approved(<AreaProfile Lugbe, curated_at=None>)      -> False  (row made by ingestion, only holding places)
        _approved(<AreaProfile Lugbe, curated_at=2026-...>)  -> True   (a draft was loaded)

    Used by: _place_list, _signals.
    """
    return profile is not None and getattr(profile, "curated_at", None) is not None


def _place_list(profile: Any, area: str) -> list[dict]:
    """The district's places with the district first. Dates count only once approved.

    Returns, e.g.:
        approved Lugbe row
        -> [{"name": "Lugbe", "searched_on": "2026-11-11"},
            {"name": "Trademore Estate", "searched_on": "2026-11-11"},
            ...,
            {"name": "FHA Lugbe", "searched_on": None}]

        unapproved Lugbe row (places added at ingestion, no research loaded)
        -> [{"name": "Lugbe", "searched_on": None},
            {"name": "Seman Estate", "searched_on": None}]

        _place_list(None, "Jahi")
        -> [{"name": "Jahi", "searched_on": None}]     (district added when missing)

    Used by: area_hint, profile_view, unsearched.
    """
    approved = _approved(profile)
    places = [
        {"name": p["name"], "searched_on": p.get("searched_on") if approved else None}
        for p in (getattr(profile, "places", None) or [])
    ]
    if _key(area) not in {_key(p["name"]) for p in places}:
        places.insert(0, {"name": area, "searched_on": None})
    return places


def _signals(profile: Any) -> list[dict]:
    """The district's findings, or [] until a person has approved them.

    Returns, e.g.:
        approved Lugbe row
        -> [{"topic": "flooding", "place": "Trademore Estate",
             "finding": "The estate flooded again in June 2024: ...",
             "source_type": "news_report", "source_url": "https://saharareporters.com/...",
             "as_of": "2024-06-24"},
            {"topic": "power", "place": "Lugbe", "finding": "AEDC's managing director said ...",
             "source_type": "news_report_of_official_statement", "source_url": "https://...",
             "as_of": "2026-05-12"},
            ...]

        unapproved row, or None
        -> []

    Used by: area_hint, profile_view.
    """
    return list(getattr(profile, "signals", None) or []) if _approved(profile) else []


# --- what the agent sees -------------------------------------------------------

def area_hint(profile: Any, area: str | None, places: list[str] | None) -> dict[str, str]:
    """One line per place for a search card, so the agent knows when there is something to tell.

    This is in code, not left to the agent remembering: a home in a flood-prone
    estate must not be shown without the agent at least knowing it could say so.
    The listing's places come first, then the district itself.

    Returns, e.g. (approved Lugbe draft, researched 2026-11-11):
        area_hint(lugbe, "Lugbe", ["Trademore Estate"])
        -> {"Trademore Estate": "3 findings (demolition, flooding): read them with "
                                "get_area_profile before presenting this home",
            "Lugbe": "7 district-wide findings (flooding, power, roads, security, water)"}

        area_hint(lugbe, "Lugbe", ["Von Road", "FHA Lugbe", "Kapwa"])
        -> {"Von Road": "researched, nothing found",
            "FHA Lugbe": "not researched yet",      (on the list, never searched)
            "Kapwa": "not researched yet",          (not on the list at all)
            "Lugbe": "7 district-wide findings (flooding, power, roads, security, water)"}

        research over six months old adds a date:
        -> {"Lugbe": "researched, nothing found, last researched 2025-01-01"}

        area_hint(None, "Jahi", [])      -> {"Jahi": "not researched yet"}
        area_hint(lugbe, None, [...])    -> {}

    Used by: tools._card, as each search_properties card's `area_info`;
    tests/test_places_units.py.
    """
    if not area:
        return {}
    listed = {_key(p["name"]): p for p in _place_list(profile, area)}
    signals = _signals(profile)
    hint = {}
    for name in [*(places or []), area]:
        place = listed.get(_key(name))
        if place is None or place["searched_on"] is None:
            hint[name] = "not researched yet"
            continue
        topics = sorted({s["topic"] for s in signals if _key(s.get("place", "")) == _key(name)})
        count = sum(_key(s.get("place", "")) == _key(name) for s in signals)
        if not count:
            hint[name] = "researched, nothing found"
        elif _key(name) == _key(area):
            hint[name] = f"{count} district-wide finding{'s' if count != 1 else ''} ({', '.join(topics)})"
        else:
            hint[name] = (f"{count} finding{'s' if count != 1 else ''} ({', '.join(topics)}): "
                          "read them with get_area_profile before presenting this home")
        if needs_research(place):
            hint[name] += f", last researched {place['searched_on']}"
    return hint


def _finding(signal: dict) -> dict:
    """A stored signal as the agent sees it: the same, minus `place` (the caller already groups by it).

    Returns, e.g.:
        -> {"topic": "demolition",
            "finding": "The FCT authorities planned to demolish parts of the estate, ...",
            "source_type": "news_report",
            "source_url": "https://saharareporters.com/...",
            "as_of": "2024-06-24"}

    Used by: _about.
    """
    return {k: signal.get(k) for k in ("topic", "finding", "source_type", "source_url", "as_of")}


# Said in the tool result itself, not only in the prompt: the costly mistake is
# telling a renter "no flooding reported" as if it meant "it doesn't flood".
NOTHING_FOUND = ("Searched and found nothing. This is NOT evidence that there is no "
                 "problem: news reports incidents, and a quiet place may just be unreported.")
NOT_RESEARCHED = "Never researched. Nothing at all is known about this place."


def _about(name: str, place: dict | None, signals: list[dict], topics: list[str]) -> dict:
    """What is known about one place, in one of three shapes. `topics` empty means all TOPICS.

    Returns, e.g. (topics = ["flooding", "demolition"]):
        researched, with findings on every asked topic
        -> {"place": "Trademore Estate", "status": "researched 2026-11-11",
            "findings": [{"topic": "flooding", ...}, {"topic": "flooding", ...},
                         {"topic": "demolition", ...}],
            "found_nothing_on": []}                 (no found_nothing_means when empty)

        researched, nothing found
        -> {"place": "Von Road", "status": "researched 2026-11-11",
            "findings": [],
            "found_nothing_on": ["flooding", "demolition"],
            "found_nothing_means": NOTHING_FOUND}

        on the list, never researched
        -> {"place": "FHA Lugbe", "status": "not researched yet", "meaning": NOT_RESEARCHED}

        not on the list (place is None)
        -> {"place": "Kapwa", "status": "not a known place in this district",
            "meaning": NOT_RESEARCHED}

    Used by: profile_view, once per asked place and once for the district.
    """
    if place is None:
        return {"place": name, "status": "not a known place in this district", "meaning": NOT_RESEARCHED}
    if place["searched_on"] is None:
        return {"place": place["name"], "status": "not researched yet", "meaning": NOT_RESEARCHED}
    mine = [s for s in signals if _key(s.get("place", "")) == _key(place["name"])
            and (not topics or s.get("topic") in topics)]
    covered = {s.get("topic") for s in mine}
    about = {
        "place": place["name"],
        "status": f"researched {place['searched_on']}",
        "findings": [_finding(s) for s in mine],
        "found_nothing_on": [t for t in (topics or TOPICS) if t not in covered],
    }
    if about["found_nothing_on"]:
        about["found_nothing_means"] = NOTHING_FOUND
    return about


def profile_view(profile: Any, area: str, places: list[str] | None = None,
                 topics: list[str] | None = None) -> dict:
    """The answer to get_area_profile: the named places, the district, and the place list.

    Findings about other places in the district are left out: the renter asked
    about these. `known_places` is what the agent matches a typed name against.
    The district itself is never repeated under `places`, even when asked for.

    Returns, e.g. (approved Lugbe draft):
        profile_view(lugbe, "Lugbe", ["Von Road", "Trademore Estate", "Kapwa"],
                     ["flooding", "demolition"])
        -> {"area": "Lugbe",
            "places": [
                {"place": "Von Road", "status": "researched 2026-11-11", "findings": [],
                 "found_nothing_on": ["flooding", "demolition"],
                 "found_nothing_means": NOTHING_FOUND},
                {"place": "Trademore Estate", "status": "researched 2026-11-11",
                 "findings": [<2 flooding>, <1 demolition>], "found_nothing_on": []},
                {"place": "Kapwa", "status": "not a known place in this district",
                 "meaning": NOT_RESEARCHED}],
            "district_wide": {"place": "Lugbe", "status": "researched 2026-11-11",
                              "findings": [{"topic": "flooding", "finding": "A 2023 ICIR review ...",
                                            ..., "as_of": "2023-07-22"}],
                              "found_nothing_on": ["demolition"],
                              "found_nothing_means": NOTHING_FOUND},
            "known_places": [{"name": "Lugbe", "researched": "2026-11-11"},
                             {"name": "Trademore Estate", "researched": "2026-11-11"},
                             ...,
                             {"name": "FHA Lugbe", "researched": "not yet"}]}

        no row, or unapproved: every place says "not researched yet", district too,
        and known_places holds whatever names the row has, all "not yet".

    Used by: tools.get_area_profile (the agent's tool); tests/test_places_units.py.
    """
    listed = _place_list(profile, area)
    by_key = {_key(p["name"]): p for p in listed}
    signals, topics = _signals(profile), list(topics or [])
    asked = [n for n in dict.fromkeys(places or []) if _key(n) != _key(area)]
    return {
        "area": area,
        "places": [_about(n, by_key.get(_key(n)), signals, topics) for n in asked],
        "district_wide": _about(area, by_key[_key(area)], signals, topics),
        "known_places": [{"name": p["name"], "researched": p["searched_on"] or "not yet"} for p in listed],
    }


# --- database ------------------------------------------------------------------

def get_profile(session, area: str):
    """The district's AreaProfile row, or None if it has none yet.

    Returns, e.g.:
        get_profile(session, "Lugbe")  -> <AreaProfile area="Lugbe", places=[...], signals=[...],
                                           curated_by=..., curated_at=...>
        get_profile(session, "Jahi")   -> None

    Used by: tools.get_area_profile; known_place_names, add_places, load_draft.
    """
    from havn.models import AreaProfile
    return session.get(AreaProfile, area)


def known_place_names(session, area: str | None) -> list[str]:
    """The district's place names, for the review dropdown. The district itself is left out.

    Returns, e.g.:
        known_place_names(session, "Lugbe")
        -> ["Trademore Estate", "Von Road", "Airport Road", ..., "Giri-Lugbe Road"]
        known_place_names(session, "Jahi")   -> []    (no row yet)
        known_place_names(session, None)     -> []

    Used by: ui/ingest_app.known_places (the multiselect options) and
    ingest.review_places (the CLI prompt).
    """
    if not area:
        return []
    profile = get_profile(session, area)
    return [p["name"] for p in (getattr(profile, "places", None) or []) if _key(p["name"]) != _key(area)]


def add_places(session, area: str | None, names: Iterable[str]) -> list[str]:
    """Put a saved listing's places on its district's list, unresearched. Returns the new ones.

    Creates the district's row (unapproved, no findings) if it has none, and puts
    the district itself on the list too, but never reports it as new.

    Returns, e.g.:
        add_places(session, "Lugbe", ["Trademore Estate", "Kapwa"])
        -> ["Kapwa"]                  (Trademore Estate was already listed)
        add_places(session, "Jahi", ["Jahi Hills"])
        -> ["Jahi Hills"]             (row created: places = [Jahi, Jahi Hills], both unresearched)
        add_places(session, "Lugbe", [])   -> []
        add_places(session, None, ["x"])   -> []

    Used by: ingest.persist (after a listing is saved, CLI and UI alike) and backfill.
    """
    from havn.models import AreaProfile
    names = list(names or [])
    if not area or not names:
        return []
    profile = get_profile(session, area)
    if profile is None:
        profile = AreaProfile(area=area, places=[], signals=[])
        session.add(profile)
    profile.places, added = merge_places(profile.places, [area, *names])
    return [name for name in added if _key(name) != _key(area)]


# --- research drafts -----------------------------------------------------------

def draft_problems(draft: dict) -> list[str]:
    """Why a research draft cannot be loaded, if it cannot. [] means it can.

    Returns, e.g.:
        draft_problems(<lugbe.json with curated_by set>)  -> []
        draft_problems(<lugbe.json as it is now>)
        -> ["curated_by is empty: a person must approve the findings before they go live"]
        draft_problems(<a draft with a bad date, an unlisted place and an unknown topic>)
        -> ["place 'Lugbe': searched_on is not a date",
            "signal 1: place 'Von Road' is not in places",
            "signal 1: topic 'vibes' is not one of flooding, power, roads, security, network, water, demolition",
            "signal 1: source_url is empty"]

    Used by: load_draft (refuses when non-empty); tests/test_places_units.py.
    """
    problems = []
    if draft.get("area") not in AREAS:
        problems.append(f"area {draft.get('area')!r} is not a district on the list")
    if not draft.get("curated_by"):
        problems.append("curated_by is empty: a person must approve the findings before they go live")
    names = {_key(p.get("name", "")) for p in draft.get("places") or []}
    if _key(draft.get("area") or "") not in names:
        problems.append("the district itself is missing from places")
    for place in draft.get("places") or []:
        try:
            _date(place.get("searched_on"))
        except ValueError:
            problems.append(f"place {place.get('name')!r}: searched_on is not a date")
    for index, signal in enumerate(draft.get("signals") or [], start=1):
        where = f"signal {index}"
        if _key(signal.get("place", "")) not in names:
            problems.append(f"{where}: place {signal.get('place')!r} is not in places")
        if signal.get("topic") not in TOPICS:
            problems.append(f"{where}: topic {signal.get('topic')!r} is not one of {', '.join(TOPICS)}")
        for field in ("finding", "source_type", "source_url", "as_of"):
            if not signal.get(field):
                problems.append(f"{where}: {field} is empty")
        try:
            _date(signal.get("as_of"))
        except ValueError:
            problems.append(f"{where}: as_of is not a date")
    return problems


def load_draft(session, draft: dict) -> list[str]:
    """Write an approved draft to its district's row. Places only in the database are kept.

    Replaces all findings, sets curated_by/curated_at, and returns the names still
    unresearched afterwards. Raises ValueError with draft_problems joined by "; ".

    Returns, e.g.:
        load_draft(session, <lugbe.json, curated_by set>)
        -> ["FHA Lugbe", "Giri-Lugbe Road"]
        same, after ingestion had added "Kapwa" to the Lugbe row
        -> ["FHA Lugbe", "Giri-Lugbe Road", "Kapwa"]   (kept, still unresearched)
        load_draft(session, <lugbe.json as it is now>)
        -> raises ValueError("curated_by is empty: ...")

    Used by: main (`python -m havn.places load <draft>`).
    """
    from havn.models import AreaProfile
    problems = draft_problems(draft)
    if problems:
        raise ValueError("; ".join(problems))
    profile = get_profile(session, draft["area"])
    if profile is None:
        profile = AreaProfile(area=draft["area"], places=[])
        session.add(profile)
    from_draft = {_key(p["name"]): p for p in draft["places"]}
    places = [from_draft.pop(_key(p["name"]), p) for p in profile.places or []]
    places += list(from_draft.values())
    profile.places = [{"name": p["name"], "searched_on": p.get("searched_on")} for p in places]
    profile.signals = [{k: s[k] for k in ("topic", "place", "finding", "source_type", "source_url", "as_of")}
                       for s in draft["signals"]]
    profile.curated_by = draft["curated_by"]
    profile.curated_at = datetime.datetime.utcnow()
    profile.updated_at = profile.curated_at
    return [p["name"] for p in profile.places if p["searched_on"] is None]


def unsearched(session, today: datetime.date | None = None) -> dict[str, list[str]]:
    """Per district, the places waiting for research (never, or over six months ago).

    Districts with nothing waiting are left out. Until a district's research is
    approved, every place on its list counts as never researched.

    Returns, e.g. (illustrative: nothing is loaded yet):
        -> {"Lugbe": ["FHA Lugbe", "Giri-Lugbe Road", "Kapwa"],
            "Gwarinpa": ["Gwarinpa (last 2026-01-04)", "Mabglobal Estate"]}
        -> {}      (everything researched in the last six months)

    Used by: main (`python -m havn.places unsearched`, the end-of-day check).
    """
    from havn.models import AreaProfile
    waiting = {}
    for profile in session.execute(select(AreaProfile).order_by(AreaProfile.area)).scalars():
        names = [
            p["name"] + (f" (last {p['searched_on']})" if p.get("searched_on") else "")
            for p in _place_list(profile, profile.area) if needs_research(p, today)
        ]
        if names:
            waiting[profile.area] = names
    return waiting


def backfill(session, mapping: dict) -> list[str]:
    """Set `places` on existing rows from a checked mapping of source_ref -> places.

    Each named place also joins its district's list (add_places). Returns the
    source_ref of every row updated, once per row. A ref with no row is skipped.

    Returns, e.g.:
        backfill(session, {"checked_by": "...", "listings": {
            "listings/h34": ["Seman Estate", "Airport Road"],
            "listings/h8": [],                         (sets places to None)
            "listings/h99": ["Nowhere"]}})            (no such row)
        -> ["listings/h34", "listings/h8"]
        backfill(session, {"checked_by": None, ...})
        -> raises ValueError("checked_by is empty: ...")

    Used by: main (`python -m havn.places backfill <mapping>`).
    """
    from havn.models import Property
    if not mapping.get("checked_by"):
        raise ValueError("checked_by is empty: check the proposed places before applying them")
    done = []
    for ref, names in mapping["listings"].items():
        rows = session.execute(select(Property).where(Property.source_ref == ref)).scalars().all()
        for row in rows:
            row.places = list(names) or None
            add_places(session, row.area, names)
            done.append(ref)
    return done


def main(argv: list[str] | None = None) -> int:
    """The CLI. Returns the exit code: 0 done, 1 refused (the reason is printed).

    Returns, e.g.:
        main(["unsearched"])                              -> 0, prints "Lugbe: FHA Lugbe, Giri-Lugbe Road"
        main(["load", "area_research/lugbe.json"])        -> 1, prints "Not done: curated_by is empty: ..."
        main(["backfill", "area_research/places_backfill.json"])  -> 0, prints "Set places on 48 row(s)."

    Used by: `python -m havn.places ...` (the __main__ block below).
    """
    from havn.db import session_scope

    parser = argparse.ArgumentParser(description="Havn place lists and area research")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("unsearched", help="Places waiting for research, per district")
    load = commands.add_parser("load", help="Load an approved research draft")
    load.add_argument("draft", type=Path)
    fill = commands.add_parser("backfill", help="Set places on existing rows from a checked file")
    fill.add_argument("mapping", type=Path)
    args = parser.parse_args(argv)
    sys.stdout.reconfigure(encoding="utf-8")

    try:
        with session_scope() as session:
            if args.command == "unsearched":
                waiting = unsearched(session)
                for area, names in waiting.items():
                    print(f"{area}: {', '.join(names)}")
                if not waiting:
                    print("Every place has been researched in the last six months.")
            elif args.command == "load":
                draft = json.loads(args.draft.read_text(encoding="utf-8"))
                still = load_draft(session, draft)
                print(f"Loaded {len(draft['signals'])} findings for {draft['area']}.")
                if still:
                    print(f"Not researched yet: {', '.join(still)}")
            else:
                done = backfill(session, json.loads(args.mapping.read_text(encoding="utf-8")))
                print(f"Set places on {len(done)} row(s).")
    except ValueError as exc:
        print(f"Not done: {exc}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
