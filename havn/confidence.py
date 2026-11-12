"""Pipeline step 5: cross-reference the sources for confidence, not for blocking.

The agent's message and what the photos and footage show are the two sources of
truth. What the agent says in the video is only context: the extraction call
reports where it contradicts the message (`context_conflicts`), and this module
checks the message and the agent's spoken claims against the footage. Where
they genuinely conflict, that conflict is written into `confidence_notes` and
surfaced to the human at the review step.

Nothing here auto-resolves a disagreement or drops a property. There is no
separate review_queue table because the human reviews every record anyway.
"""
from __future__ import annotations

if not __package__:
    # Run as a plain file (python havn/confidence.py): put the project root on the path so
    # the `havn` package imports below resolve.
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import re

from havn.extract import Extraction
from havn.media import MediaAnalysis
from havn.vocab import AREAS


def check_area_against_location(extraction: Extraction) -> list[str]:
    """Flag an `area` that disagrees with a listed district named in `location_raw`.

    The extraction model has answered "Gwarinpa" while copying "Estate at Galadimawa"
    into `location_raw`, and `area` is what every filtered search matches on, so a
    wrong one hides the home. This flags and never corrects: a location can name a
    nearby district too ("close to Jabi"), and that call belongs to the human.
    """
    location = extraction.location_raw or ""
    named = [a for a in AREAS if re.search(rf"\b{re.escape(a)}\b", location, re.IGNORECASE)]
    if not named or extraction.area in named:
        return []
    return [f"Location says '{location}', which names {' / '.join(named)}, "
            f"but the area is {extraction.area or 'empty'}."]


def compare_claims_and_footage(
    extraction: Extraction, media: MediaAnalysis | None
) -> list[str]:
    """Flag claims the footage does not support.

    Deliberately one-directional and conservative: the footage showing fewer
    bedrooms than claimed is worth a note, while the footage showing more is
    usually just a room the agent did not count (a boys' quarters, a store).
    """
    if media is None:
        return []

    notes: list[str] = []
    seen = media.bedrooms_visible
    if extraction.bedrooms is not None and seen is not None and seen < extraction.bedrooms:
        notes.append(
            f"Listing claims {extraction.bedrooms} bedroom(s); only {seen} could be "
            "distinguished in the footage. May be a filming gap rather than a "
            "discrepancy."
        )

    room_types = {room.room_type for room in media.rooms}
    if extraction.property_type == "self_contain" and {"bedroom", "sitting_room"} <= room_types:
        notes.append(
            "Listing says self-contain, but the footage shows a separate bedroom "
            "and sitting room, which is a mini flat or larger."
        )

    if media.completion_state == "unfinished":
        notes.append(
            "Footage suggests the unit is not finished (exposed work or missing "
            "fittings visible), which the listing text does not mention."
        )

    if media.agent_claims_new and media.newness == "previously_occupied":
        notes.append(
            "The agent says the place is new, but the footage shows signs of "
            f"previous occupation: {media.newness_evidence or 'no detail given'}"
        )

    if media.media_consistency:
        notes.append(f"Photos and videos may show different units: {media.media_consistency}")

    return notes


def footage_concerns(media: MediaAnalysis | None) -> list[str]:
    """Defects the footage shows, each with its evidence and where to look.

    Both certainties reach the human at review. Only `clear` ones are meant to
    reach a renter; `possible` ones are for the human to confirm or dismiss.
    """
    if media is None:
        return []
    return [
        f"[{c.certainty}] {c.issue}: {c.evidence} ({c.source})"
        for c in sorted(media.all_concerns(), key=lambda c: c.certainty != "clear")
    ]


def build_confidence_notes(
    *,
    extraction: Extraction,
    context_conflicts: list[str],
    media: MediaAnalysis | None,
    fee_exclusions: list[str],
    total_cross_check: str | None,
    geocode_note: str | None,
    extraction_ambiguities: list[str],
) -> dict:
    """Assemble the `confidence_notes` JSONB payload.

    Grouped by origin so the human at the review step can tell "the agent was
    vague" apart from "our sources disagree" at a glance.
    """
    notes = {
        "source_conflicts": (
            list(context_conflicts)
            + check_area_against_location(extraction)
            + compare_claims_and_footage(extraction, media)
        ),
        "footage_concerns": footage_concerns(media),
        "fee_exclusions": list(fee_exclusions),
        "extraction_ambiguities": list(extraction_ambiguities),
    }
    if total_cross_check:
        notes["stated_total_check"] = total_cross_check
    if geocode_note:
        notes["geocoding"] = geocode_note

    return {key: value for key, value in notes.items() if value}
