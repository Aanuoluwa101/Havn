"""Ingest one listing from the browser: the UI version of `python -m havn.ingest`.

    streamlit run ui/ingest_app.py

Disposable by design (see CLAUDE.md, Frontend): it calls havn/ingest.py
directly, so the pipeline has one implementation and this file only lays it out.

Streamlit re-runs this whole script on every click. Everything expensive -- the
Gemini analysis above all, which the free tier allows 20 times a day -- runs
once, behind the Process button, and the result lives in session_state.
"""
from __future__ import annotations

import re
import shutil
import sys
import uuid
from pathlib import Path

# Streamlit runs this as a plain script: put the project root on the path so
# the `havn` package imports below resolve.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd
import streamlit as st
from pydantic import ValidationError

from havn.config import DEFAULT_CONTACT_NUMBER, PROJECT_ROOT
from havn.db import session_scope
from havn.ingest import (
    Candidate,
    ListingError,
    _money,
    build_candidate,
    edit_candidate,
    find_possible_duplicates,
    load_listing,
    persist,
    retry_media,
)
from havn.media import PHOTO_SUFFIXES, VIDEO_MIME_TYPES, Concern
from havn.models import Property
from havn.places import known_place_names
from havn.vocab import AREAS, PROPERTY_TYPES

LISTINGS_DIR = PROJECT_ROOT / "listings"
_SOURCE = re.compile(r"video\s*(\d+)\s*@\s*(?:(\d+):)?(\d+):(\d{2})", re.IGNORECASE)

st.set_page_config(page_title="Havn ingestion", layout="wide")
state = st.session_state
state.setdefault("candidate", None)
state.setdefault("version", 0)       # bumped per candidate, so form widgets start fresh
state.setdefault("seek", {})         # video index -> start second
state.setdefault("saved", None)
state.setdefault("media_retries", 0)


def reset() -> None:
    state.candidate, state.seek, state.saved, state.media_retries = None, {}, None, 0
    state.version += 1


# --- step 1: choose or create the listing ---------------------------------------

def next_listing_name() -> str:
    numbers = [int(p.name) for p in LISTINGS_DIR.iterdir() if p.is_dir() and p.name.isdigit()]
    return str(max(numbers, default=0) + 1)


def parse_media_paths(raw: str) -> list[Path]:
    """One path per line. Quotes are dropped, so Windows' "Copy as path" works as is."""
    lines = (line.strip().strip("\"'").strip() for line in raw.splitlines())
    return [Path(line).expanduser() for line in lines if line]


def media_path_problems(paths: list[Path]) -> list[str]:
    allowed = {*VIDEO_MIME_TYPES, *PHOTO_SUFFIXES}
    problems = []
    for path in paths:
        if not path.is_file():
            problems.append(f"Not a file on this computer: {path}")
        elif path.suffix.lower() not in allowed:
            problems.append(f"Not a supported video or photo: {path}")
    return problems


def create_listing_folder(name: str, message: str, contact: str, files, paths: list[Path] = ()) -> Path:
    if not re.fullmatch(r"[\w-]+", name):
        raise ListingError("Use letters, digits, - or _ for the folder name.")
    folder = LISTINGS_DIR / name
    if folder.exists() and any(folder.iterdir()):
        raise ListingError(f"listings/{name} already exists and is not empty.")
    # Checked before anything is written, so a bad path leaves no half-made folder
    # that would then block a retry under the same name.
    problems = media_path_problems(list(paths))
    names = [Path(f.name).name.lower() for f in files] + [p.name.lower() for p in paths]
    problems += [f"Two files are both named {n}." for n in sorted({n for n in names if names.count(n) > 1})]
    if problems:
        raise ListingError(" ".join(problems))
    folder.mkdir(parents=True, exist_ok=True)
    (folder / f"{name}.txt").write_text(message.strip() + "\n", encoding="utf-8")
    if contact.strip() and contact.strip() != DEFAULT_CONTACT_NUMBER:
        (folder / "contact.txt").write_text(contact.strip() + "\n", encoding="utf-8")
    for upload in files:
        (folder / Path(upload.name).name).write_bytes(upload.getbuffer())
    for path in paths:
        shutil.copy2(path, folder / path.name)  # a copy: the original stays where it is
    return folder


def process(folder: Path, skip_media: bool) -> None:
    listing = load_listing(folder)
    with st.status(f"Processing {listing.source_ref}", expanded=True) as status:
        candidate = build_candidate(listing, skip_media=skip_media, on_step=status.write)
        status.update(label=f"Processed {listing.source_ref}", state="complete", expanded=False)
    reset()
    state.candidate = candidate


def preview_media(videos: list, photos: list) -> None:
    """Watch a listing's media before spending a Gemini request on it.

    Takes local paths and Streamlit uploads alike: nothing here is processed or
    saved, and the player only streams what is already on this machine.
    """
    if not (videos or photos):
        st.caption("No videos or photos to preview.")
        return
    columns = st.columns(3)
    for index, video in enumerate(videos):
        suffix = Path(str(getattr(video, "name", video))).suffix.lower()
        with columns[index % 3]:
            st.caption(Path(str(getattr(video, "name", video))).name)
            st.video(video if hasattr(video, "getbuffer") else str(video),
                     format=VIDEO_MIME_TYPES.get(suffix, "video/mp4"))
    if photos:
        st.image([p if hasattr(p, "getbuffer") else str(p) for p in photos], width=180)


def input_screen() -> None:
    st.title("Ingest a listing")
    new_tab, existing_tab = st.tabs(["New listing", "Existing folder"])

    with new_tab:
        message = st.text_area("Agent's message (required)", height=220,
                               help="The only source for price and fees.")
        media = st.file_uploader(
            "Videos and photos", accept_multiple_files=True,
            type=[s.lstrip(".") for s in (*VIDEO_MIME_TYPES, *PHOTO_SUFFIXES)],
        )
        raw_paths = st.text_area(
            "Or file paths on this computer, one per line", height=100,
            placeholder=r"D:\houses\h5.mp4",
            help="Copied into the listing folder, the same as an upload. The originals are not moved.",
        )
        paths = parse_media_paths(raw_paths)
        path_problems = media_path_problems(paths)
        for problem in path_problems:
            st.error(problem)
        chosen = [*(media or []), *(p for p in paths if not media_path_problems([p]))]
        if chosen:
            preview_media([f for f in chosen if Path(f.name).suffix.lower() in VIDEO_MIME_TYPES],
                          [f for f in chosen if Path(f.name).suffix.lower() in PHOTO_SUFFIXES])
        left, right = st.columns(2)
        name = left.text_input("Folder name", value=next_listing_name(),
                               help="Saved as listings/<name>/, usable by the CLI and the evals too.")
        contact = right.text_input("Agent's number", value=DEFAULT_CONTACT_NUMBER)
        skip = st.checkbox("Skip media analysis (saves one of Gemini's 20 daily requests)",
                           key="skip_new")
        if st.button("Process", type="primary", disabled=not message.strip() or bool(path_problems)):
            try:
                folder = create_listing_folder(name, message, contact, media or [], paths)
                process(folder, skip)
                st.rerun()
            except Exception as exc:
                st.error(f"{type(exc).__name__}: {exc}")

    with existing_tab:
        folders = sorted((p for p in LISTINGS_DIR.iterdir() if p.is_dir()),
                         key=lambda p: (not p.name.isdigit(), int(p.name) if p.name.isdigit() else 0, p.name))
        choice = st.selectbox("Listing folder", [p.name for p in folders])
        if choice:
            try:
                listing = load_listing(LISTINGS_DIR / choice)
                st.text(listing.text)
                preview_media(listing.videos, listing.photos)
            except ListingError as exc:
                st.error(str(exc))
        skip = st.checkbox("Skip media analysis (saves one of Gemini's 20 daily requests)",
                           key="skip_existing")
        if st.button("Process folder", type="primary", disabled=not choice):
            try:
                process(LISTINGS_DIR / choice, skip)
                st.rerun()
            except Exception as exc:
                st.error(f"{type(exc).__name__}: {exc}")


# --- step 2: review ----------------------------------------------------------

def seconds_of(source: str) -> tuple[int, int] | None:
    match = _SOURCE.search(source)
    if not match:
        return None
    video, hours, minutes, secs = match.groups()
    return int(video), int(hours or 0) * 3600 + int(minutes) * 60 + int(secs)


def seek_button(source: str, key: str) -> None:
    target = seconds_of(source)
    if target and st.button(f"Play {source}", key=key):
        video, second = target
        state.seek[video] = second
        st.rerun()


def media_column(candidate: Candidate) -> None:
    listing = candidate.listing
    for index, video in enumerate(listing.videos, start=1):
        start = state.seek.get(index, 0)
        st.caption(f"video {index}" + (f", from {start // 60:02d}:{start % 60:02d}" if start else ""))
        st.video(str(video), start_time=start, autoplay=bool(start))
    if listing.photos:
        st.image([str(p) for p in listing.photos],
                 caption=[f"photo {i}" for i in range(1, len(listing.photos) + 1)], width=180)
    if not (listing.videos or listing.photos):
        st.info("No media in this listing.")


def _optional_index(options: list, value) -> int:
    return options.index(value) if value in options else 0


def known_places(area: str | None) -> list[str]:
    """The district's place list, read fresh: another listing may have added to it."""
    try:
        with session_scope() as session:
            return known_place_names(session, area)
    except Exception as exc:  # noqa: BLE001 - the form must still render
        st.warning(f"Could not read {area}'s places: {exc}")
        return []


def edit_form(candidate: Candidate) -> None:
    e, v = candidate.extraction, state.version
    money = dict(min_value=0.0, step=10_000.0, format="%.0f", placeholder="none")

    with st.form(f"edits-{v}"):
        types = [None, *PROPERTY_TYPES]
        areas = [None, *AREAS]
        a, b, c = st.columns(3)
        property_type = a.selectbox("Type", types, index=_optional_index(types, e.property_type),
                                    format_func=lambda t: "-" if t is None else t.replace("_", " "))
        bedrooms = b.number_input("Bedrooms", value=e.bedrooms, min_value=0, step=1, placeholder="none")
        area = c.selectbox("Area", areas, index=_optional_index(areas, e.area),
                           format_func=lambda t: "-" if t is None else t)
        location_raw = st.text_input("Location, as written", value=e.location_raw or "")
        known = known_places(e.area)
        places = st.multiselect(
            "Places in the district", options=list(dict.fromkeys([*known, *e.places])), default=e.places,
            accept_new_options=True, placeholder="none",
            help="Pick the known spelling where one fits. A name typed in joins "
                 f"{e.area or 'the district'}'s list as not researched, once the listing is saved.",
        )
        st.caption(f"Known in {e.area or 'this district'}: {', '.join(known) or 'none yet'}. "
                   "Never used to filter a search, only to pick what is said about the area.")

        a, b, c = st.columns(3)
        rent = a.number_input("Rent", value=e.rent, **money)
        caution_fee = b.number_input("Caution fee", value=e.caution_fee, **money)
        agency_legal_pct = c.number_input("Agency + legal %", value=e.agency_legal_pct, min_value=0.0,
                                          step=0.5, format="%.1f", placeholder="none")
        a, b, c = st.columns(3)
        service_charge = a.number_input("Service charge (yearly)", value=e.service_charge, **money)
        management_fee = b.number_input("Management fee", value=e.management_fee, min_value=0.0,
                                        step=1.0, format="%.2f", placeholder="none")
        management_fee_is_percent = c.checkbox("Management fee is a % of rent",
                                               value=e.management_fee_is_percent)
        a, b, c = st.columns(3)
        inspection_fee = a.number_input("Inspection fee", value=e.inspection_fee, **money)
        other_fees = b.number_input("Other fees", value=e.other_fees, **money)
        other_fees_recurring = c.checkbox("Other fees recur", value=e.other_fees_recurring)
        other_fees_note = st.text_input("Other fees, in the agent's words", value=e.other_fees_note or "")
        a, b = st.columns(2)
        stated_total_package = a.number_input("Agent's stated total", value=e.stated_total_package, **money)
        contact = b.text_input("Agent's number", value=candidate.listing.contact_number)
        eligibility_notes = st.text_input("Eligibility", value=e.eligibility_notes or "")

        if st.form_submit_button("Apply changes"):
            changes = {
                "property_type": property_type, "bedrooms": bedrooms, "area": area,
                "location_raw": location_raw or None, "places": places, "rent": rent, "caution_fee": caution_fee,
                "agency_legal_pct": agency_legal_pct, "service_charge": service_charge,
                "management_fee": management_fee, "management_fee_is_percent": management_fee_is_percent,
                "inspection_fee": inspection_fee, "other_fees": other_fees,
                "other_fees_recurring": other_fees_recurring, "other_fees_note": other_fees_note or None,
                "stated_total_package": stated_total_package, "eligibility_notes": eligibility_notes or None,
            }
            try:
                state.candidate = edit_candidate(candidate, changes, contact_number=contact.strip())
                st.rerun()
            except ValidationError as exc:
                st.error(str(exc))


def concern_line(concern: Concern, key: str) -> None:
    colour = "red" if concern.certainty == "clear" else "orange"
    st.markdown(f":{colour}[**{concern.certainty}**] **{concern.issue}**: {concern.evidence} "
                f"_({concern.source})_")
    seek_button(concern.source, key)


def media_tab(candidate: Candidate) -> None:
    media = candidate.media.analysis
    if media is None:
        st.info("No media analysis: " + ("; ".join(candidate.media.problems) or "skipped or no media."))
        if candidate.media.problems:
            if state.media_retries:
                st.caption(f"Tried again {state.media_retries} time(s), still failing.")
            if st.button("Try again", type="primary", key=f"retry-media-{state.version}"):
                state.media_retries += 1
                with st.status("Retrying media analysis", expanded=True) as status:
                    state.candidate = retry_media(candidate, on_step=status.write)
                st.rerun()
            st.caption("Your edits are kept. Each try can use one of Gemini's 20 daily requests.")
        return
    st.write(media.summary)
    facts = {
        "bedrooms seen": media.bedrooms_visible, "bathrooms seen": media.bathrooms_visible,
        "ACs seen": media.ac_units_seen, "finish": media.finish_quality,
        "fittings": media.fittings_quality, "completion": media.completion_state,
        "newness": media.newness, "agent says new": media.agent_claims_new,
        "natural light": media.natural_light, "occupied": media.occupied,
        "building": media.building_form,
    }
    st.dataframe(pd.DataFrame([{k: v for k, v in facts.items() if v is not None}]), hide_index=True)
    if media.newness_evidence:
        st.caption(f"Newness evidence: {media.newness_evidence}")
    if media.media_consistency:
        st.warning(f"Photos and videos may show different units: {media.media_consistency}")

    st.dataframe(pd.DataFrame([{
        "room": r.room_type.replace("_", " "), "size": r.size_impression, "floor": r.floor,
        "ceiling": r.ceiling, "walls": r.walls, "fittings": ", ".join(r.fittings),
        "seen at": ", ".join(r.sources),
    } for r in media.rooms]), hide_index=True)

    concerns = media.all_concerns()
    st.subheader(f"Concerns ({len(concerns)})")
    if not concerns:
        st.write("None reported.")
    for index, concern in enumerate(sorted(concerns, key=lambda c: c.certainty != "clear")):
        concern_line(concern, key=f"concern-{state.version}-{index}")


def notes_tab(candidate: Candidate) -> None:
    if not candidate.confidence_notes:
        st.success("No confidence notes.")
    for group, items in candidate.confidence_notes.items():
        st.markdown(f"**{group.replace('_', ' ')}**")
        for item in ([items] if isinstance(items, str) else items):
            st.markdown(f"- {item}")
    e = candidate.extraction
    if e.other_notes:
        st.markdown("**The agent also says** (unverified)")
        for note in e.other_notes:
            st.markdown(f"- {note}")
    if e.features:
        st.markdown("**Features in the message:** " + ", ".join(e.features))


def decision_section(candidate: Candidate) -> None:
    st.divider()
    st.subheader("Save")
    try:
        with session_scope() as session:
            existing = [(str(r.id), f"{(r.property_type or '?').replace('_', ' ')} in {r.area} "
                                    f"@ {_money(r.rent)} ({r.source_ref or 'no ref'}, {str(r.id)[:8]})")
                        for r in find_possible_duplicates(session, candidate.fields["area"],
                                                          candidate.fields["rent"])]
    except Exception as exc:
        st.error(f"Could not read existing properties: {exc}")
        return

    options = ["new"] + [row_id for row_id, _ in existing]
    labels = {"new": "Save as a new property", **{i: f"Update: {label}" for i, label in existing}}
    if existing:
        st.caption("Existing properties in the same area and rent range, to jog your memory. "
                   "Nothing is matched automatically.")
    choice = st.radio("Decision", options, format_func=labels.get, label_visibility="collapsed")

    save, discard = st.columns([1, 5])
    if save.button("Save", type="primary"):
        try:
            with st.status("Saving", expanded=True) as status:
                target = None
                if choice != "new":
                    with session_scope() as session:
                        target = session.get(Property, uuid.UUID(choice))
                        session.expunge(target)
                row_id = persist(candidate, "update" if target else "new", target, on_step=status.write)
                status.update(label="Saved", state="complete")
            state.saved = row_id
            st.rerun()
        except Exception as exc:
            st.error(f"Save failed, nothing written: {type(exc).__name__}: {exc}")
    if discard.button("Discard"):
        reset()
        st.rerun()
    st.caption("Discarding writes nothing and uploads nothing. The listing folder stays on disk.")


def review_screen(candidate: Candidate) -> None:
    st.title(f"Review {candidate.source_ref}")
    if state.saved:
        st.success(f"Saved as {state.saved}.")
        if st.button("Ingest another listing", type="primary"):
            reset()
            st.rerun()
        return

    f = candidate.fields
    a, b, c, d = st.columns(4)
    a.metric("Move-in total (our sum)", _money(f["total_move_in_cost"]))
    b.metric("Agent's stated total", _money(f["stated_total_package"]))
    c.metric("Area", f["area"] or "unresolved")
    d.metric("Geocoded", f"{float(f['lat']):.4f}, {float(f['lng']):.4f}" if f["lat"] else "no")

    left, right = st.columns([2, 3])
    with left:
        media_column(candidate)
    with right:
        edit_form(candidate)

    media, notes, said, message, embedded = st.tabs(
        ["What the media shows", "Confidence notes", "Said in the video", "Message", "Embedding text"]
    )
    with media:
        media_tab(candidate)
    with notes:
        notes_tab(candidate)
    with said:
        analysis = candidate.media.analysis
        st.text(analysis.said() if analysis and analysis.said() else "Nothing said or written in the media.")
    with message:
        st.text(candidate.listing.text)
    with embedded:
        st.text(candidate.embedding_text)

    decision_section(candidate)


if state.candidate is None:
    input_screen()
else:
    review_screen(state.candidate)
