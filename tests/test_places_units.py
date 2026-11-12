"""Unit tests for place lists and area findings: what must hold whatever the model does.

That an unresearched place is never told as "nothing found", that one place's
findings never come back for another, that places can never filter a search,
and that unapproved research never reaches chat. Nothing here touches a database
or makes a network call.
"""
from __future__ import annotations

import datetime
import json
import uuid
from pathlib import Path
from types import SimpleNamespace

import pytest

from havn import ingest
from havn.extract import Extraction
from havn.places import (
    NOT_RESEARCHED,
    NOTHING_FOUND,
    area_hint,
    draft_problems,
    merge_places,
    needs_research,
    profile_view,
)
from havn.tools import TOOLS, SearchArgs, _card

LUGBE_DRAFT = Path(__file__).resolve().parents[1] / "area_research" / "lugbe.json"
TODAY = datetime.date.today().isoformat()


def finding(place: str, topic: str = "flooding", text: str = "It flooded.") -> dict:
    return {"topic": topic, "place": place, "finding": text, "source_type": "news_report",
            "source_url": "https://example.com", "as_of": "2026-09-02"}


def profile(places=None, signals=None, approved=True) -> SimpleNamespace:
    return SimpleNamespace(
        places=places if places is not None else [
            {"name": "Lugbe", "searched_on": TODAY},
            {"name": "Trademore Estate", "searched_on": TODAY},
            {"name": "Von Road", "searched_on": TODAY},
            {"name": "Seman Estate", "searched_on": None},
        ],
        signals=signals if signals is not None else [
            finding("Trademore Estate"),
            finding("Trademore Estate", "demolition"),
            finding("Lugbe", "power"),
            finding("Giri-Lugbe Road", "security"),
        ],
        curated_at=datetime.datetime.now() if approved else None,
    )


class TestPlaceList:
    def test_new_names_join_unresearched_and_known_ones_are_not_repeated(self):
        places, added = merge_places([{"name": "Von Road", "searched_on": "2026-11-11"}],
                                     ["von  road", "Seman Estate", "Seman Estate"])
        assert added == ["Seman Estate"]
        assert places == [{"name": "Von Road", "searched_on": "2026-11-11"},
                          {"name": "Seman Estate", "searched_on": None}]

    def test_a_different_spelling_is_a_different_place_until_a_human_says_otherwise(self):
        _, added = merge_places([{"name": "Trademore Estate", "searched_on": None}], ["trade more estate"])
        assert added == ["trade more estate"]

    @pytest.mark.parametrize("searched_on, due", [(None, True), ("2026-11-01", False), ("2026-01-01", True)])
    def test_research_is_due_when_never_done_or_over_six_months_old(self, searched_on, due):
        assert needs_research({"name": "x", "searched_on": searched_on}, datetime.date(2026, 11, 11)) is due


class TestAreaHint:
    def test_counts_findings_per_place_and_says_when_a_place_was_never_researched(self):
        hint = area_hint(profile(), "Lugbe", ["Trademore Estate", "Von Road", "Seman Estate"])
        assert hint == {
            "Trademore Estate": "2 findings (demolition, flooding): read them with "
                                "get_area_profile before presenting this home",
            "Von Road": "researched, nothing found",
            "Seman Estate": "not researched yet",
            "Lugbe": "1 district-wide finding (power)",
        }

    def test_a_place_missing_from_the_list_is_not_researched(self):
        assert area_hint(profile(), "Lugbe", ["Aleita"])["Aleita"] == "not researched yet"

    def test_unapproved_research_counts_for_nothing(self):
        hint = area_hint(profile(approved=False), "Lugbe", ["Trademore Estate"])
        assert set(hint.values()) == {"not researched yet"}

    def test_a_district_with_no_row_yet(self):
        assert area_hint(None, "Jahi", []) == {"Jahi": "not researched yet"}

    def test_stale_research_says_when(self):
        stale = profile(places=[{"name": "Lugbe", "searched_on": "2025-01-01"}], signals=[])
        assert "last researched 2025-01-01" in area_hint(stale, "Lugbe", [])["Lugbe"]


class TestProfileView:
    def test_only_the_asked_places_and_the_district_come_back(self):
        view = profile_view(profile(), "Lugbe", ["Von Road"])
        assert [p["place"] for p in view["places"]] == ["Von Road"]
        assert "Trademore" not in json.dumps(view["places"] + [view["district_wide"]])
        von = view["places"][0]
        assert von["findings"] == [] and "flooding" in von["found_nothing_on"]
        assert view["district_wide"]["findings"][0]["topic"] == "power"

    def test_unresearched_and_unknown_places_say_so_and_carry_no_findings(self):
        view = profile_view(profile(), "Lugbe", ["Seman Estate", "Aleita"])
        assert [p["status"] for p in view["places"]] == [
            "not researched yet", "not a known place in this district"]
        assert all("findings" not in p and p["meaning"] == NOT_RESEARCHED for p in view["places"])

    def test_found_nothing_carries_its_meaning(self):
        von = profile_view(profile(), "Lugbe", ["Von Road"])["places"][0]
        assert von["found_nothing_means"] == NOTHING_FOUND and "NOT evidence" in NOTHING_FOUND

    def test_topic_filter(self):
        view = profile_view(profile(), "Lugbe", ["Trademore Estate"], ["demolition"])
        trademore = view["places"][0]
        assert [f["topic"] for f in trademore["findings"]] == ["demolition"]
        assert trademore["found_nothing_on"] == []
        assert view["district_wide"]["found_nothing_on"] == ["demolition"]

    def test_known_places_are_offered_for_matching_a_typed_name(self):
        names = [p["name"] for p in profile_view(profile(), "Lugbe")["known_places"]]
        assert names == ["Lugbe", "Trademore Estate", "Von Road", "Seman Estate"]

    def test_unapproved_research_is_never_shown(self):
        view = profile_view(profile(approved=False), "Lugbe", ["Trademore Estate"])
        assert view["places"][0]["status"] == "not researched yet"
        assert view["district_wide"]["status"] == "not researched yet"


class TestDrafts:
    def test_the_lugbe_draft_only_lacks_approval(self):
        draft = json.loads(LUGBE_DRAFT.read_text(encoding="utf-8"))
        problems = draft_problems(draft)
        if draft.get("curated_by"):
            assert problems == []
        else:
            assert len(problems) == 1 and "curated_by" in problems[0]

    def test_a_finding_about_an_unlisted_place_or_topic_is_refused(self):
        draft = {"area": "Lugbe", "curated_by": "me",
                 "places": [{"name": "Lugbe", "searched_on": "2026-11-11"}],
                 "signals": [finding("Von Road"), finding("Lugbe", "vibes")]}
        problems = " ".join(draft_problems(draft))
        assert "'Von Road' is not in places" in problems and "'vibes'" in problems


class TestPlacesNeverFilter:
    def test_search_takes_no_places(self):
        assert not any("place" in name for name in SearchArgs.model_fields)

    def test_cards_carry_the_hint(self):
        row = SimpleNamespace(
            id=uuid.uuid4(), property_type="flat", bedrooms=1, area="Lugbe",
            location_raw="trade more estate phase 3, lugbe", places=["Trademore Estate"],
            rent=1_000_000, total_move_in_cost=None, eligibility_notes=None,
            media_tags=None, confidence_notes=None,
        )
        card = _card(row, SearchArgs(), {"Lugbe": profile()})
        assert card["area_info"]["Trademore Estate"].startswith("2 findings")

    def test_the_tool_is_registered(self):
        assert "get_area_profile" in TOOLS


class TestExtractedPlaces:
    def test_places_are_plain_letters_without_blanks_or_repeats(self):
        extraction = Extraction(places=["ŠĒMÄN Estate", "📍", "Seman Estate", "airport road"])
        assert extraction.places == ["SEMAN Estate", "Seman Estate", "airport road"]

    def test_choosing_a_known_spelling_is_not_recorded_as_a_hand_edit(self, tmp_path):
        candidate = ingest.assemble(ingest.Candidate(
            listing=ingest.Listing(path=tmp_path, text="Selfcon, trade more estate"),
            extraction=Extraction(area="Lugbe", places=["trade more estate"]),
            media=ingest.MediaResult(),
            located=ingest.GeocodeResult(lat=None, lng=None, provider=None, confidence=None, matched_name=None),
        ))
        candidate = ingest.edit_candidate(candidate, {"places": ["Trademore Estate"]})
        assert candidate.fields["places"] == ["Trademore Estate"]
        assert candidate.hand_edits == []
        assert "edited_by_hand" not in candidate.confidence_notes
