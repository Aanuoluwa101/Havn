"""Manual-trigger ingestion CLI, one listing per run.

This is deliberately a human-in-the-loop script, not an automated crawler. At
seed-data scale a human deciding "have I already got this one?" is faster and
more accurate than a similarity model, so the script's job is to do all the
expensive work once, lay the result out clearly, and then ask.

It takes one listing at a time -- a folder holding that listing's message,
videos and photos -- because that is the unit a human reviews, and the unit a
dashboard will hand it later.

Everything expensive happens here and is cached in Postgres: media analysis,
geocoding, embedding. The chat agent reads only finished rows.

The split that keeps this honest: the model reads messy text and returns typed
numbers (havn/extract.py), Python does every sum (havn/fees.py), and where the
two disagree with the agent's own stated total the difference becomes a
confidence note rather than a silent correction.

The agent's message and what the media shows are the sources of truth. What
the agent says in the video is context for the extraction, never a source, so
the message is required.

    python -m havn.ingest listings/7
    python -m havn.ingest listings/7 --dry-run
    python -m havn.ingest listings/7 --skip-media

A listing folder holds:

    7.txt           the agent's message (required)
    *.mp4, *.mov    walk-through videos, any number
    *.jpg, *.png    photos, any number (the first 10 are analysed)
    contact.txt     the agent's phone number, optional

The media analysis is also written to media_analysis.json in the folder, for
inspection; it is never read back.
"""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass, field
from decimal import Decimal
from pathlib import Path
from typing import Callable

from rich.console import Console
from rich.markup import escape
from rich.panel import Panel
from rich.table import Table
from sqlalchemy import select

if not __package__:
    # Run as a plain file (python havn/ingest.py): put the project root on the path so
    # the `havn` package imports below resolve.
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from havn.confidence import build_confidence_notes
from havn.config import DEFAULT_CONTACT_NUMBER, PROJECT_ROOT
from havn.db import session_scope
from havn.embedding import build_embedding_text, embed_document
from havn.extract import Extraction, extract_from_text
from havn.fees import compute_total_move_in_cost, cross_check_stated_total
from havn.geocode import GeocodeResult, geocode
from havn.media import (
    PHOTO_SUFFIXES,
    VIDEO_MIME_TYPES,
    MediaAnalysis,
    analyze_media,
    describe_media,
)
from havn.models import Property
from havn.places import add_places, known_place_names

console = Console()

MEDIA_ANALYSIS_FILE = "media_analysis.json"


@dataclass
class Listing:
    """One listing's input, before any processing."""

    path: Path
    text: str
    videos: list[Path] = field(default_factory=list)
    photos: list[Path] = field(default_factory=list)
    contact_number: str = DEFAULT_CONTACT_NUMBER

    @property
    def source_ref(self) -> str:
        """Which input produced a row, so a re-run is recognisable at review."""
        try:
            return self.path.resolve().relative_to(PROJECT_ROOT).as_posix()
        except ValueError:
            return self.path.name


class ListingError(RuntimeError):
    pass


def load_listing(folder: Path) -> Listing:
    if not folder.is_dir():
        raise ListingError(f"{folder} is not a folder")

    files = [p for p in folder.iterdir() if p.is_file()]
    texts = [p for p in files if p.suffix.lower() == ".txt" and p.stem.lower() != "contact"]
    if len(texts) != 1:
        raise ListingError(
            f"{folder} has {len(texts)} message files"
            f"{' (' + ', '.join(p.name for p in texts) + ')' if texts else ''}; "
            "expected exactly one. The agent's message is required: it is the "
            "only source for price and fees."
        )
    # Kept verbatim: raw_description is the unedited source, and
    # de-obfuscating it is the model's job, not a pre-pass of ours.
    text = texts[0].read_text(encoding="utf-8", errors="replace")
    if not text.strip():
        raise ListingError(f"{texts[0]} is empty.")

    contact_file = folder / "contact.txt"
    contact = contact_file.read_text(encoding="utf-8").strip() if contact_file.exists() else ""

    return Listing(
        path=folder,
        text=text,
        videos=sorted(p for p in files if p.suffix.lower() in VIDEO_MIME_TYPES),
        photos=sorted(p for p in files if p.suffix.lower() in PHOTO_SUFFIXES),
        contact_number=contact or DEFAULT_CONTACT_NUMBER,
    )


# --- processing -------------------------------------------------------------

def _print_step(message: str) -> None:
    console.print(f"  [dim]{message}[/]")


@dataclass
class MediaResult:
    """Everything the media contributed, or nothing if there was none."""

    analysis: MediaAnalysis | None = None
    problems: list[str] = field(default_factory=list)


def analyse_listing_media(listing: Listing, on_step: Callable[[str], None] = _print_step) -> MediaResult:
    """Analyse every video and photo in one call.

    Failures are collected rather than raised: a property with a broken video is
    still a property, and the human sees what went wrong in the notes.
    """
    result = MediaResult()
    if not (listing.videos or listing.photos):
        return result

    on_step(f"analysing {len(listing.videos)} video(s) and {len(listing.photos)} photo(s) with Gemini")
    try:
        result.analysis = analyze_media(listing.videos, listing.photos)
        (listing.path / MEDIA_ANALYSIS_FILE).write_text(
            json.dumps(result.analysis.model_dump(exclude_none=True), indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
    except Exception as exc:
        result.problems.append(f"Media analysis failed: {exc}")
    return result


@dataclass
class Candidate:
    """A fully processed property row, awaiting the human's decision.

    `extraction`, `media` and `located` are the processed inputs; everything else
    is derived from them by `assemble`, so a hand edit re-derives the move-in
    total, the notes and the embedding text instead of patching them.
    """

    listing: Listing
    extraction: Extraction
    media: MediaResult
    located: GeocodeResult
    hand_edits: list[str] = field(default_factory=list)
    fields: dict = field(default_factory=dict)
    confidence_notes: dict = field(default_factory=dict)
    embedding_text: str = ""

    @property
    def source_ref(self) -> str:
        return self.listing.source_ref


def assemble(candidate: Candidate) -> Candidate:
    """Derive the row, the notes and the embedding text from the processed inputs."""
    extraction, analysis = candidate.extraction, candidate.media.analysis
    total, fee_exclusions = compute_total_move_in_cost(extraction)
    notes = build_confidence_notes(
        extraction=extraction,
        context_conflicts=extraction.context_conflicts,
        media=analysis,
        fee_exclusions=fee_exclusions,
        total_cross_check=cross_check_stated_total(total, extraction),
        geocode_note=candidate.located.note,
        extraction_ambiguities=list(extraction.ambiguities) + candidate.media.problems,
    )
    if candidate.hand_edits:
        # Kept on the row: what the model got wrong is worth knowing later.
        notes["edited_by_hand"] = list(candidate.hand_edits)

    candidate.embedding_text = build_embedding_text(
        extraction,
        media_description=describe_media(analysis) if analysis else None,
        other_notes=extraction.other_notes,
    )
    candidate.confidence_notes = notes
    candidate.fields = {
        **extraction.model_dump(include=PROPERTY_COLUMNS),
        "lat": candidate.located.lat,
        "lng": candidate.located.lng,
        "total_move_in_cost": total,
        "contact_number": candidate.listing.contact_number,
        "source": "whatsapp_agent",
        "source_ref": candidate.source_ref,
        "raw_description": candidate.listing.text,
        "photo_urls": None,     # filled at save time, after the upload
        "video_urls": None,
        "video_transcript": analysis.said() if analysis else None,
        "other_notes": extraction.other_notes or None,
        "media_tags": analysis.model_dump(exclude_none=True) if analysis else None,
        "embedding_text": candidate.embedding_text,
        "confidence_notes": notes or None,
    }
    return candidate


def build_candidate(
    listing: Listing, *, skip_media: bool = False, on_step: Callable[[str], None] = _print_step
) -> Candidate:
    # Media first: what the agent says in the video is context for the extraction.
    # A message offering several houses is not handled: one listing is one house,
    # and whoever prepares the folder splits it.
    media = MediaResult() if skip_media else analyse_listing_media(listing, on_step)

    on_step("extracting the message with Groq")
    extraction = extract_from_text(
        listing.text,
        speech=media.analysis.speech_transcript if media.analysis else None,
        on_screen_text=media.analysis.on_screen_text if media.analysis else None,
    )

    on_step("geocoding")
    located = geocode(extraction.location_raw, extraction.area)
    return assemble(Candidate(listing=listing, extraction=extraction, media=media, located=located))


def edit_candidate(candidate: Candidate, changes: dict, *, contact_number: str | None = None) -> Candidate:
    """Apply a human's corrections and re-derive everything that depends on them.

    Each change is recorded as "field: old -> new" in the `edited_by_hand` note,
    except `places`: picking the district list's spelling of a place the model
    wrote its own way is the review step working, not the model getting it wrong.
    """
    changes = {k: v for k, v in changes.items() if getattr(candidate.extraction, k) != v}
    edits = [f"{k}: {getattr(candidate.extraction, k)!r} -> {v!r}" for k, v in changes.items()
             if k != "places"]
    if contact_number is not None and contact_number != candidate.listing.contact_number:
        edits.append(f"contact_number: {candidate.listing.contact_number!r} -> {contact_number!r}")
        candidate.listing.contact_number = contact_number
    if not changes and not edits:
        return candidate

    # Validated, so a typo cannot put a non-vocabulary area into the row.
    candidate.extraction = Extraction.model_validate({**candidate.extraction.model_dump(), **changes})
    if {"location_raw", "area"} & changes.keys():
        candidate.located = geocode(candidate.extraction.location_raw, candidate.extraction.area)
    candidate.hand_edits.extend(edits)
    return assemble(candidate)


def retry_media(candidate: Candidate, on_step: Callable[[str], None] = _print_step) -> Candidate:
    """Run a failed media analysis again without discarding the candidate.

    The message's fields stay as they are, hand edits included: what was said in
    the video never fills a field, so the only things it can change are the two
    it is allowed to reach, `context_conflicts` and `other_notes`.
    """
    candidate.media = analyse_listing_media(candidate.listing, on_step)
    analysis = candidate.media.analysis
    if analysis is not None:
        # The analysis is already paid for: a Groq failure here must not lose it.
        on_step("cross-checking the message against the video with Groq")
        try:
            fresh = extract_from_text(
                candidate.listing.text,
                speech=analysis.speech_transcript,
                on_screen_text=analysis.on_screen_text,
            )
            candidate.extraction = candidate.extraction.model_copy(update={
                "context_conflicts": fresh.context_conflicts,
                "other_notes": fresh.other_notes,
            })
        except Exception as exc:
            candidate.media.problems.append(
                f"Video not cross-checked against the message: {exc}"
            )
    return assemble(candidate)


# Extraction fields stored as-is on the property row. The rest (features,
# unstated_fees, ambiguities, context_conflicts) feed notes and the embedding.
PROPERTY_COLUMNS = {
    "bedrooms", "property_type", "area", "location_raw", "places", "rent", "caution_fee",
    "agency_legal_pct", "service_charge", "management_fee",
    "management_fee_is_percent", "inspection_fee", "other_fees", "other_fees_note",
    "other_fees_recurring", "stated_total_package", "eligibility_notes",
}


# --- human decision point ---------------------------------------------------

def find_possible_duplicates(session, area: str | None, rent) -> list[Property]:
    """Existing rows in the same area and rent range, to jog the human's memory.

    This does not auto-match or auto-merge -- it is a short list to look at.
    """
    if not area:
        return []
    statement = select(Property).where(Property.area == area)
    if rent:
        low, high = Decimal(str(rent)) * Decimal("0.75"), Decimal(str(rent)) * Decimal("1.25")
        statement = statement.where(Property.rent.between(low, high))
    return list(session.execute(statement.limit(10)).scalars())


def _money(value) -> str:
    return f"{Decimal(str(value)):,.0f}" if value not in (None, "") else "-"


def render(candidate: Candidate) -> None:
    fields = candidate.fields

    management = "-"
    if fields["management_fee"] is not None:
        management = (
            f"{fields['management_fee']:g}% of rent"
            if fields["management_fee_is_percent"]
            else _money(fields["management_fee"])
        )

    other = "-"
    if fields["other_fees"] is not None:
        other = _money(fields["other_fees"])
        if fields["other_fees_note"]:
            other += f" ({fields['other_fees_note']})"

    table = Table(show_header=False, box=None, padding=(0, 2, 0, 0))
    rows = [
        ("type", f"{(fields['property_type'] or '?').replace('_', ' ')} "
                 f"({fields['bedrooms'] if fields['bedrooms'] is not None else '?'} bed)"),
        ("area", fields["area"] or "[red]unresolved[/]"),
        ("location", fields["location_raw"] or "-"),
        ("places", escape(", ".join(fields["places"] or [])) or "-"),
        ("coords", f"{fields['lat']}, {fields['lng']}" if fields["lat"] else "[yellow]not geocoded[/]"),
        ("rent", _money(fields["rent"])),
        ("caution", _money(fields["caution_fee"])),
        ("agency/legal", f"{fields['agency_legal_pct']:g}%" if fields["agency_legal_pct"] else "-"),
        ("service charge", _money(fields["service_charge"])),
        ("management", management),
        ("inspection", _money(fields["inspection_fee"])),
        ("other fees", other),
        ("move-in total", f"[bold]{_money(fields['total_move_in_cost'])}[/]"),
        ("agent's total", _money(fields["stated_total_package"])),
        ("eligibility", fields["eligibility_notes"] or "-"),
        ("agent also says", escape("\n".join(fields["other_notes"] or [])) or "-"),
        ("contact", fields["contact_number"]),
    ]
    for label, value in rows:
        table.add_row(f"[dim]{label}[/]", str(value))

    console.print(Panel(table, title=candidate.source_ref,
                        border_style="cyan"))

    if candidate.media.analysis:
        console.print(Panel(_media_lines(candidate.media.analysis), title="what the media shows",
                            border_style="magenta"))

    if candidate.confidence_notes:
        note_lines: list[str] = []
        for group, items in candidate.confidence_notes.items():
            heading = group.replace("_", " ")
            for item in ([items] if isinstance(items, str) else items):
                note_lines.append(f"[bold]{heading}[/]: {escape(str(item))}")
        console.print(Panel("\n".join(note_lines), title="confidence notes",
                            border_style="yellow"))

    if fields.get("video_transcript"):
        console.print(Panel(escape(fields["video_transcript"][:800]),
                            title="said in the media", border_style="dim"))


def _media_lines(media: MediaAnalysis) -> str:
    counts = ", ".join(
        f"{label} {value}" for label, value in (
            ("bedrooms", media.bedrooms_visible),
            ("bathrooms", media.bathrooms_visible),
            ("ACs", media.ac_units_seen),
        ) if value is not None
    )
    unit = " | ".join(
        str(v).replace("_", " ") for v in (
            media.finish_quality and f"{media.finish_quality} finish",
            media.completion_state,
            media.building_form,
            media.newness,
            media.occupied and "occupied",
            counts,
        ) if v
    )
    lines = [escape(media.summary), f"[dim]{escape(unit)}[/]"]
    for room in media.rooms:
        details = [
            room.size_impression,
            room.floor and f"{room.floor} floor",
            room.ceiling != "not_seen" and f"{room.ceiling} ceiling",
            *room.fittings,
        ]
        lines.append(
            f"  [bold]{room.room_type.replace('_', ' ')}[/] "
            f"{escape(', '.join(d for d in details if d))} [dim]({escape(', '.join(room.sources[:3]))})[/]"
        )
    return "\n".join(lines)


def prompt_decision(candidate: Candidate, existing: list[Property]) -> tuple[str, Property | None]:
    """Ask the human: new property, update to an existing one, or skip."""
    if existing:
        console.print("[bold]Existing properties in the same area and rent range:[/]")
        for index, row in enumerate(existing, start=1):
            console.print(
                f"  [{index}] {(row.property_type or '?').replace('_', ' ')} "
                f"in {row.area} @ {_money(row.rent)} "
                f"[dim]({row.source_ref or 'no ref'}, {str(row.id)[:8]})[/]"
            )
        console.print("  [dim]These are shown to jog your memory; nothing is auto-matched.[/]")

    while True:
        answer = console.input(
            "[bold cyan]insert as new / update N / skip?[/] [i]n / u<N> / s[/] > "
        ).strip().lower()
        if answer in {"n", "new", ""}:
            return "new", None
        if answer in {"s", "skip"}:
            return "skip", None
        if answer.startswith("u"):
            digits = answer[1:].strip()
            if digits.isdigit() and 1 <= int(digits) <= len(existing):
                return "update", existing[int(digits) - 1]
        console.print("[red]Enter 'n' for new, 'u2' to update row 2, or 's' to skip.[/]")


def persist(
    candidate: Candidate, decision: str, target: Property | None,
    on_step: Callable[[str], None] = _print_step,
) -> str:
    """Upload the media, embed, and write. Returns the row's id.

    Both the upload and the embedding happen only after the decision, so a
    skipped or discarded listing leaves nothing in the bucket and costs nothing.
    A failed upload stops the save: a row whose photos never arrived is worse
    than no row, and the human is right there to retry.
    """
    listing = candidate.listing
    fields = dict(candidate.fields)
    if listing.photos or listing.videos:
        on_step("uploading media")
        from havn.storage import upload_many  # supabase client only when writing

        if listing.photos:
            fields["photo_urls"] = upload_many(listing.photos, source_ref=listing.source_ref)
        if listing.videos:
            fields["video_urls"] = upload_many(listing.videos, source_ref=listing.source_ref)

    on_step("embedding")
    vector = embed_document(candidate.embedding_text)

    fields["places"] = fields.get("places") or None
    with session_scope() as session:
        if decision == "update" and target is not None:
            row = session.get(Property, target.id)
            for key, value in fields.items():
                # Never blank an existing value with a null from a thinner
                # second message about the same property.
                if value is not None:
                    setattr(row, key, value)
            row.embedding = vector
            on_step(f"updated {str(row.id)[:8]}")
        else:
            row = Property(**fields, embedding=vector)
            session.add(row)
            session.flush()
            on_step(f"inserted {str(row.id)[:8]}")
        # Only now, after the save: a discarded listing must not queue research.
        added = add_places(session, row.area, row.places or [])
        if added:
            on_step(f"new place(s) for {row.area}, not researched yet: {', '.join(added)}")
        return str(row.id)


def review_places(candidate: Candidate) -> Candidate:
    """CLI: show the suggested places next to the district's list, and let the human fix them."""
    area = candidate.extraction.area
    if not area:
        return candidate
    with session_scope() as session:
        known = known_place_names(session, area)
    console.print(f"[bold]Places[/] suggested from the message: "
                  f"{escape(', '.join(candidate.extraction.places)) or '(none)'}")
    console.print(f"  [dim]already known in {area}: {escape(', '.join(known)) or '(none yet)'}[/]")
    console.print("  [dim]Use a known spelling where one fits; anything else joins the list as "
                  "not researched.[/]")
    answer = console.input("[bold cyan]places, comma-separated[/] [i](Enter keeps them, - for none)[/] > ").strip()
    if not answer:
        return candidate
    places = [] if answer == "-" else [p.strip() for p in answer.split(",") if p.strip()]
    return edit_candidate(candidate, {"places": places})


# --- entrypoint -------------------------------------------------------------

def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Havn ingestion: one listing, human-in-the-loop")
    parser.add_argument("listing", type=Path,
                        help="Folder holding one listing's message, videos and photos")
    parser.add_argument("--skip-media", action="store_true",
                        help="Message text only: no media analysis")
    parser.add_argument("--dry-run", action="store_true",
                        help="Process and display, but upload and write nothing")
    args = parser.parse_args(argv)

    try:
        listing = load_listing(args.listing)
    except ListingError as exc:
        console.print(f"[red]{exc}[/]")
        return 1

    console.rule(f"[bold]{listing.source_ref}[/]")
    console.print(f"  [dim]{len(listing.videos)} video(s), {len(listing.photos)} photo(s)[/]")
    try:
        candidate = build_candidate(listing, skip_media=args.skip_media)
    except Exception as exc:
        console.print(f"[red]Failed to process {listing.source_ref}: {exc}[/]")
        return 1

    render(candidate)
    if args.dry_run:
        console.print("[dim]dry run: nothing written.[/]")
        return 0

    candidate = review_places(candidate)
    with session_scope() as session:
        existing = find_possible_duplicates(
            session, candidate.fields["area"], candidate.fields["rent"]
        )
    decision, target = prompt_decision(candidate, existing)

    if decision == "skip":
        console.print("  [dim]skipped[/]")
        return 0

    persist(candidate, decision, target)
    return 0


if __name__ == "__main__":
    sys.exit(main())
