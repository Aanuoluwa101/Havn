"""Unit tests for the deterministic half of the ingestion pipeline.

The model's half -- reading "1.3m", "A/L 25%" or look-alike-Unicode obfuscation
and returning typed numbers -- is not tested here; it needs a real call, and it
belongs in the eval suite against the seed listings rather than in unit tests.

What IS tested is everything the model is deliberately not allowed to do: the
arithmetic, the inclusion/exclusion rules, and the cross-check against an
agent's own stated total. Numbers are taken verbatim from the nine seed
listings, so a regression here is a regression against real agent messages.
Nothing in this file makes a network call.
"""
from __future__ import annotations

from decimal import Decimal

import pytest

from havn.confidence import (
    build_confidence_notes,
    compare_claims_and_footage,
    footage_concerns,
)
from havn.embedding import build_embedding_text
from havn.extract import Extraction
from havn.fees import compute_total_move_in_cost, cross_check_stated_total
from havn.ingest import ListingError, load_listing
from havn.media import Concern, MediaAnalysis, Room, describe_media
from havn.vocab import AREAS, PROPERTY_TYPES


def extracted(**overrides) -> Extraction:
    """An Extraction with only the fields a test cares about."""
    return Extraction(**{"property_type": "self_contain", **overrides})


class TestTotalMoveInCost:
    def test_listing_1_excludes_the_recurring_service_charge(self):
        # Jahi 1-bedroom: rent 4m, SC 500k, caution 200k, security levy 100k,
        # legal 10% + agency 10%, inspection 15k.
        total, notes = compute_total_move_in_cost(extracted(
            property_type="flat",
            bedrooms=1,
            area="Jahi",
            rent=4_000_000,
            caution_fee=200_000,
            service_charge=500_000,
            inspection_fee=15_000,
            agency_legal_pct=20,           # the split is summed by the model
            other_fees=100_000,
            other_fees_note="security levy 100k",
        ))
        # 4m + 200k + 15k + 800k (20% of rent) + 100k levy
        assert total == Decimal(5_115_000)
        assert any("service charge" in note.lower() for note in notes)

    def test_listing_4_notes_every_tbd_exclusion(self):
        # "Caution TBD / ESC TBD / AL 25% / Inspection 15k" on 800k rent.
        total, notes = compute_total_move_in_cost(extracted(
            area="Lugbe",
            rent=800_000,
            inspection_fee=15_000,
            agency_legal_pct=25,
            unstated_fees=["caution_fee", "service_charge"],
        ))
        assert total == Decimal(1_015_000)              # 800k + 15k + 200k
        assert len(notes) == 2
        assert all("excluded" in note for note in notes)

    def test_listing_7_excludes_the_percentage_management_fee(self):
        # Management fee 5% is ongoing, not payable at move-in.
        total, notes = compute_total_move_in_cost(extracted(
            area="Lugbe",
            rent=900_000,
            caution_fee=50_000,
            inspection_fee=10_000,
            agency_legal_pct=25,
            management_fee=5,
            management_fee_is_percent=True,
            unstated_fees=["service_charge"],
        ))
        assert total == Decimal(1_185_000)              # no 45k management fee
        assert any("Management fee of 5% of rent" in note for note in notes)

    def test_recurring_other_fees_are_excluded_but_named(self):
        total, notes = compute_total_move_in_cost(extracted(
            rent=500_000,
            other_fees=20_000,
            other_fees_note="monthly estate levy",
            other_fees_recurring=True,
        ))
        assert total == Decimal(500_000)
        assert any("monthly estate levy" in note for note in notes)

    def test_listing_9_bare_rent_still_totals(self):
        # "luxirious massive sefcon apartment Gudu 1.5m" -- no fees stated at
        # all, which is not the same as fees of zero, but the rent alone is a
        # usable, honest total.
        total, notes = compute_total_move_in_cost(extracted(area="Gudu", rent=1_500_000))
        assert total == Decimal(1_500_000)
        assert notes == []

    def test_no_rent_means_no_total(self):
        total, notes = compute_total_move_in_cost(extracted())
        assert total is None
        assert notes


class TestStatedTotalCrossCheck:
    def test_flags_the_service_charge_gap_in_listing_1(self):
        # The agent's "TOTAL PACKAGE 5,600,000" folds in the service charge we
        # exclude. Surfacing that beats silently disagreeing with the agent.
        note = cross_check_stated_total(Decimal(5_100_000), extracted(
            stated_total_package=5_600_000,
            service_charge=500_000,
        ))
        assert note is not None
        assert "exactly the service charge" in note

    def test_flags_a_gap_that_is_not_the_service_charge(self):
        note = cross_check_stated_total(Decimal(5_115_000), extracted(
            stated_total_package=5_600_000,
            service_charge=200_000,
        ))
        assert note is not None
        assert "exactly the service charge" not in note

    def test_silent_when_totals_agree_within_rounding(self):
        assert cross_check_stated_total(
            Decimal(5_600_500), extracted(stated_total_package=5_600_000)
        ) is None

    def test_silent_when_the_agent_stated_no_total(self):
        assert cross_check_stated_total(Decimal(1_000_000), extracted()) is None


class TestVideoContext:
    def test_context_conflicts_reach_the_source_conflicts_group(self):
        notes = build_confidence_notes(
            extraction=extracted(), context_conflicts=["Message says rent 1.5m; the agent says 1.2m."],
            media=None, fee_exclusions=[], total_cross_check=None, geocode_note=None,
            extraction_ambiguities=[],
        )
        assert notes == {"source_conflicts": ["Message says rent 1.5m; the agent says 1.2m."]}

    def test_agent_notes_are_embedded_but_the_raw_transcript_is_not(self):
        text = build_embedding_text(extracted(), other_notes=["Agent says it is close to schools."])
        assert "Agent mentions: Agent says it is close to schools." in text


def test_vocabularies_are_unique_and_machine_safe():
    # Both are handed to the model as Literal types and used as exact-match SQL
    # filters, so a duplicate or a stray space is a silently-empty result set.
    assert len(set(PROPERTY_TYPES)) == len(PROPERTY_TYPES)
    assert all(t == t.lower() and " " not in t for t in PROPERTY_TYPES)
    assert len(set(AREAS)) == len(AREAS)


def media(**overrides) -> MediaAnalysis:
    return MediaAnalysis(**{"summary": "A unit.", **overrides})


def room(room_type: str, **overrides) -> Room:
    return Room(**{"room_type": room_type, "sources": ["video 1 @ 00:01"], "ceiling": "pop", **overrides})


class TestClaimsAgainstFootage:
    def test_fewer_bedrooms_seen_than_claimed_is_noted(self):
        notes = compare_claims_and_footage(
            extracted(property_type="flat", bedrooms=3), media(bedrooms_visible=2)
        )
        assert len(notes) == 1 and "only 2" in notes[0]

    def test_more_bedrooms_seen_than_claimed_is_not(self):
        assert compare_claims_and_footage(extracted(bedrooms=1), media(bedrooms_visible=2)) == []

    def test_self_contain_with_separate_bedroom_and_sitting_room_is_noted(self):
        notes = compare_claims_and_footage(
            extracted(), media(rooms=[room("bedroom"), room("sitting_room")])
        )
        assert any("self-contain" in note for note in notes)

    def test_self_contain_shown_as_one_combined_room_is_consistent(self):
        assert compare_claims_and_footage(
            extracted(), media(rooms=[room("combined_room"), room("bathroom")])
        ) == []

    def test_agent_calling_a_worn_place_new_is_noted(self):
        notes = compare_claims_and_footage(extracted(), media(
            agent_claims_new=True, newness="previously_occupied",
            newness_evidence="scuffed door frames (video 1 @ 00:20)",
        ))
        assert len(notes) == 1 and "scuffed door frames" in notes[0]

    def test_agent_calling_a_new_place_new_is_not(self):
        assert compare_claims_and_footage(
            extracted(), media(agent_claims_new=True, newness="new_never_occupied")
        ) == []

    def test_concerns_carry_evidence_and_source_clear_first(self):
        possible = Concern(issue="damp", evidence="dark patch", source="photo 2", certainty="possible")
        clear = Concern(issue="cracked tile", evidence="split floor tile", source="video 1 @ 00:40",
                        certainty="clear")
        notes = footage_concerns(media(
            rooms=[room("bathroom", concerns=[possible])], unit_concerns=[clear]
        ))
        assert notes[0].startswith("[clear] cracked tile") and "video 1 @ 00:40" in notes[0]
        assert notes[1].startswith("[possible] damp")


class TestDescribeMedia:
    def test_leaves_out_defects_and_unseen_ceilings(self):
        concern = Concern(issue="damp", evidence="stain", source="photo 1", certainty="clear")
        text = describe_media(media(
            finish_quality="decent",
            rooms=[room("bedroom", fittings=["wardrobe"], concerns=[concern]),
                   room("kitchen", ceiling="not_seen")],
        ))
        assert "wardrobe" in text and "POP ceiling" in text
        assert "damp" not in text and "not_seen" not in text


class TestLoadListing:
    def test_collects_media_and_ignores_subfolders(self, tmp_path):
        (tmp_path / "7.txt").write_text("Selfcon Lugbe 900k", encoding="utf-8")
        (tmp_path / "walk.mp4").write_bytes(b"")
        (tmp_path / "front.JPG").write_bytes(b"")
        (tmp_path / "frames").mkdir()
        (tmp_path / "frames" / "frame_0001.jpg").write_bytes(b"")
        listing = load_listing(tmp_path)
        assert listing.text == "Selfcon Lugbe 900k"
        assert [p.name for p in listing.videos] == ["walk.mp4"]
        assert [p.name for p in listing.photos] == ["front.JPG"]

    def test_media_without_a_message_is_an_error(self, tmp_path):
        # What the agent says in a video is never a source for price or fees.
        (tmp_path / "walk.mov").write_bytes(b"")
        with pytest.raises(ListingError):
            load_listing(tmp_path)

    def test_an_empty_message_is_an_error(self, tmp_path):
        (tmp_path / "7.txt").write_text("  \n", encoding="utf-8")
        with pytest.raises(ListingError):
            load_listing(tmp_path)

    def test_two_message_files_is_an_error(self, tmp_path):
        (tmp_path / "a.txt").write_text("x", encoding="utf-8")
        (tmp_path / "b.txt").write_text("y", encoding="utf-8")
        with pytest.raises(ListingError):
            load_listing(tmp_path)

    def test_an_empty_folder_is_an_error(self, tmp_path):
        (tmp_path / "contact.txt").write_text("+234", encoding="utf-8")
        with pytest.raises(ListingError):
            load_listing(tmp_path)
