"""Pipeline steps 2-3: one Gemini call over every video and photo of a listing.

All of a listing's media goes into a single request rather than one call per
file merged afterwards, for three reasons:

  - a photo of the bedroom and the video's pass through it are ONE room; only a
    call that sees both can avoid double-counting bedrooms and ACs;
  - staged photos and a dim walk-through can disagree, and the model can say so
    where a merge in Python would have to pick a winner;
  - photos of a different unit from the video is a known scam pattern, and
    a merge would bury it. `media_consistency` asks about it outright.

Every observation cites where it came from ("video 1 @ 01:23", "photo 3"), so a
human can check any claim in seconds and nothing is blended without a source.

The call returns two kinds of thing, kept strictly apart:

  - SAID: a verbatim transcript and any on-screen text. They are handed to
    `extract_from_text` as unverified context next to the agent's message,
    never as a source of facts in their own right.
  - SEEN: rooms, fittings, finish, and defects. These come from the pixels
    only, never from what the agent says, because they are cross-checked
    against the agent's claims downstream (havn/confidence.py).

Gemini never sees the agent's message. Knowing "it's a self-contain" would help
it label rooms and would also bias what it reports seeing, which defeats the
cross-check.

Runs once, at ingestion. Nothing here runs at chat time.
"""
from __future__ import annotations

import io
import mimetypes
import time
from pathlib import Path
from typing import Literal, Optional, Sequence

from google.genai import types
from PIL import Image, ImageOps
from pydantic import BaseModel, Field

if not __package__:
    # Run as a plain file (python havn/media.py listings/7): put the project root
    # on the path so the `havn` package imports below resolve.
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from havn.config import GEMINI_MEDIA_MODEL
from havn.llm.gemini_client import get_client

# Formats Gemini accepts for video. .m4v is mp4 under another name.
VIDEO_MIME_TYPES = {
    ".mp4": "video/mp4",
    ".m4v": "video/mp4",
    ".mov": "video/quicktime",
    ".mpeg": "video/mpeg",
    ".mpg": "video/mpeg",
    ".avi": "video/x-msvideo",
    ".webm": "video/webm",
    ".wmv": "video/x-ms-wmv",
    ".3gp": "video/3gpp",
    ".flv": "video/x-flv",
}
PHOTO_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp"}

# Agents send bursts of near-identical photos; past ten, more adds tokens and no
# information. Downscaled because a 4000px phone photo shows a cracked tile no
# better at this resolution, and ten of them would blow the inline limit.
MAX_PHOTOS = 10
PHOTO_MAX_SIDE = 1024

# Walk-throughs pan slowly; one frame every two seconds still catches each room.
VIDEO_FPS = 0.5

# Inline requests cap at 20 MB, and inline bytes travel base64-encoded (+33%).
# Above this, videos go through the Files API instead.
INLINE_LIMIT_BYTES = 14 * 1024 * 1024

DEFAULT_RESOLUTION = "low"
DEFAULT_THINKING = "low"

_RESOLUTIONS = {
    "low": types.MediaResolution.MEDIA_RESOLUTION_LOW,
    "medium": types.MediaResolution.MEDIA_RESOLUTION_MEDIUM,
    "high": types.MediaResolution.MEDIA_RESOLUTION_HIGH,
}


class MediaAnalysisError(RuntimeError):
    pass


# --- schema -----------------------------------------------------------------

RoomType = Literal[
    "bedroom",
    "sitting_room",
    "combined_room",     # a self-contain's single room, for sleeping and living
    "kitchen",
    "bathroom",          # with a shower or bath
    "toilet",            # WC and basin only
    "dining_area",
    "corridor",
    "balcony",
    "store",
    "boys_quarters",
    "exterior",
    "unclear_room",      # an empty room whose use cannot be told
]


class Concern(BaseModel):
    """A defect a renter would want to know about that the agent would not mention."""

    issue: str = Field(description="Short name: 'damp', 'cracked floor tiles', 'exposed wiring'")
    evidence: str = Field(
        description="What exactly is visible, concretely: 'brown water stain "
        "spreading from the ceiling corner above the window'"
    )
    source: str = Field(description="'video N @ MM:SS' or 'photo N'")
    certainty: Literal["clear", "possible"] = Field(
        description="'clear' only when unmistakable; 'possible' when light, "
        "distance, blur or angle leaves real doubt"
    )


class Room(BaseModel):
    room_type: RoomType
    sources: list[str] = Field(
        description="Every place this room appears: 'video 1 @ 00:12', 'photo 2'"
    )
    size_impression: Optional[Literal["cramped", "average", "spacious"]] = Field(
        default=None,
        description="Against ordinary Abuja rentals, allowing for wide-angle "
        "phone lenses. Null if you cannot judge.",
    )
    floor: Optional[
        Literal["tiled", "bare_concrete", "wooden", "marble", "vinyl", "terrazzo", "mixed"]
    ] = Field(default=None, description="Null if the floor is not visible")
    ceiling: Literal["pop", "pvc", "plasterboard", "asbestos", "exposed", "not_seen"] = Field(
        description="'pop' is moulded plaster, often with recessed spotlights; "
        "'pvc' is plastic strips or panels. 'not_seen' if never in shot."
    )
    walls: Optional[
        Literal["fresh_paint", "worn_paint", "peeling_or_stained", "unpainted", "wall_tiles", "wallpaper"]
    ] = None
    fittings: list[str] = Field(
        default_factory=list,
        description="Things fixed to or supplied with the room, not the "
        "occupant's belongings: wardrobe, kitchen cabinets, sink, split AC "
        "unit, ceiling fan, water heater, shower, bathtub, WC, wash-hand basin, "
        "burglary-proof window bars, security door",
    )
    concerns: list[Concern] = Field(default_factory=list)


class MediaAnalysis(BaseModel):
    # --- SAID -----------------------------------------------------------------
    speech_transcript: Optional[str] = Field(
        default=None,
        description="Everything spoken, verbatim, each video's part prefixed "
        "'[video N]'. Null if nobody speaks.",
    )
    on_screen_text: Optional[str] = Field(
        default=None,
        description="Captions, price cards, watermarks or text on photos, "
        "verbatim, each prefixed with its source. Null if none.",
    )

    # --- SEEN -----------------------------------------------------------------
    rooms: list[Room] = Field(default_factory=list)
    bedrooms_visible: Optional[int] = Field(
        default=None,
        description="Distinct bedrooms you can tell apart; a self-contain's "
        "combined room counts as 1. Null if unsure.",
    )
    bathrooms_visible: Optional[int] = None
    ac_units_seen: Optional[int] = Field(
        default=None, description="Distinct AC units across all media, each counted once"
    )
    finish_quality: Optional[Literal["bare", "basic", "decent", "modern", "luxury"]] = None
    fittings_quality: Optional[Literal["basic", "standard", "premium"]] = None
    completion_state: Optional[Literal["finished", "nearly_finished", "unfinished"]] = None
    natural_light: Optional[Literal["bright", "moderate", "dim"]] = None
    occupied: Optional[bool] = Field(
        default=None, description="True when someone is clearly living there"
    )
    newness: Optional[Literal["new_never_occupied", "recently_renovated", "previously_occupied"]] = Field(
        default=None,
        description="From what is seen only. Null if you cannot tell.",
    )
    newness_evidence: Optional[str] = Field(
        default=None,
        description="What you saw that decided `newness`, with sources: 'protective "
        "film still on the wardrobe doors (video 1 @ 00:40)'",
    )
    agent_claims_new: Optional[bool] = Field(
        default=None,
        description="True if the speech or on-screen text says the place is new, "
        "newly built or never lived in. Null if it is not mentioned.",
    )
    building_form: Optional[
        Literal["gated_compound", "fenced_compound", "apartment_block", "standalone_house", "under_construction"]
    ] = Field(
        default=None,
        description="'gated_compound' ONLY if a gate is actually visible. Null "
        "if the outside is not shown.",
    )
    unit_concerns: list[Concern] = Field(
        default_factory=list,
        description="Defects outside any one room: compound, drainage, building exterior",
    )
    media_consistency: Optional[str] = Field(
        default=None,
        description="If photos and videos seem to show different units, the "
        "mismatch with sources. Null when they agree or there is one item.",
    )
    summary: str = Field(
        description="1-2 plain sentences on the unit itself (layout, finish, "
        "fittings), from what is seen only. No defects, no occupant's things."
    )

    def all_concerns(self) -> list[Concern]:
        return [c for room in self.rooms for c in room.concerns] + list(self.unit_concerns)

    def said(self) -> str | None:
        """Speech and on-screen text together, as stored in `video_transcript`."""
        parts = [p.strip() for p in (self.speech_transcript, self.on_screen_text) if p and p.strip()]
        return "\n\n".join(parts) or None


# --- prompt -----------------------------------------------------------------

PROMPT = """You are looking at the photos and walk-through videos for ONE rental
property in Abuja, Nigeria, sent by a letting agent. Your notes are used by an
assistant that works for the renter and describes places honestly, including
what the agent would rather not mention.

Each item in the input is labelled "video N" or "photo N". Cite a video moment
as "video N @ MM:SS" and a photo as "photo N".

## 1. Write down what is SAID
- `speech_transcript`: everything spoken, verbatim, in the language spoken
  (often Nigerian English or Pidgin). Prefix each video's part with
  "[video N]". Do not summarise, translate, tidy or interpret.
- `on_screen_text`: text written in the media (captions, price cards,
  watermarks, text on photos), verbatim, prefixed with its source.
Prices, fees and locations belong ONLY in these two fields.

## 2. Describe what is SEEN
Every observation field comes from what is visible, never from what was said.
If the agent says "two bedrooms" and you can tell only one apart,
`bedrooms_visible` is 1.

### Rooms
- Describe each distinct room once, listing every source it appears in. The
  same room filmed twice, or photographed from another angle, is ONE room.
- Decide what a room is from what is in it. A bed makes it a bedroom. A sofa
  or TV area makes it a sitting room only if a separate bedroom is also seen.
  A self-contain is a single room used for both sleeping and living, plus its
  own bathroom: when you see only one main room, it is `combined_room`, not a
  sitting room. An empty room whose use you cannot tell is `unclear_room`.
- `ceiling`: always report it when the ceiling is in shot, and use `not_seen`
  when it never is.
- `size_impression`: compare with ordinary Abuja rental rooms, remembering that
  phone wide-angle lenses make rooms look larger than they are.
- `fittings`: things fixed to or supplied with the room. The current
  occupant's furniture and belongings are not fittings.

### Concerns: the most important part, and the easiest to get wrong
A concern is a defect a renter would want to know about: damp, mould, water
stains, cracks, broken or missing fittings, exposed wiring, unfinished
plumbing, peeling paint, poor drainage, rubbish.
- `evidence` must say concretely what is visible. If you cannot describe it
  concretely, it is not a concern.
- `certainty` is `clear` only when the defect is unmistakable, `possible`
  when light, distance, blur or angle leaves real doubt.
These are NOT concerns:
- cartons, packaging, tools, paint buckets or dust inside a unit still being
  finished. That is what `completion_state` records, so set it instead.
- the current occupant's belongings, mess, decorations, or coloured lighting
  (LED strips, blue or red bulbs).
- a wet floor on its own: it may just have been mopped. Damp means staining,
  mould, tide marks or peeling.
- anything outside that you glimpse only distantly or through a window.

### The whole unit
- `occupied`: true when someone clearly lives there (furniture in use,
  clothes, personal items).
- `newness`, judged from what is seen: `new_never_occupied` when nobody has
  lived there yet (protective film or stickers on fittings, untouched sanitary
  ware, no wear on floors, switches or door frames); `recently_renovated` when
  fresh work sits alongside older wear; `previously_occupied` when there is
  ordinary wear, marks or patching, or someone lives there now. Put what decided
  it in `newness_evidence`. Null if you cannot tell. Separately, set
  `agent_claims_new` to true if the speech or on-screen text says it is new or
  newly built, whatever the footage shows.
- `building_form`: `gated_compound` ONLY if you actually see a gate. A wall or
  fence alone is `fenced_compound`. Null if the outside is not shown.
- `bedrooms_visible`, `bathrooms_visible`, `ac_units_seen`: count distinct ones
  across all media without counting the same one twice.
- `finish_quality`, `fittings_quality`: judge against ordinary Abuja rental
  stock, not luxury listings. Tiled floors, a POP ceiling and fitted wardrobes
  are "decent", not "luxury". Do not guess brands.
- `media_consistency`: if the photos and videos seem to show different units
  (different tiles, kitchen layout, windows), describe the mismatch with
  sources.
- `summary`: one or two plain sentences on the unit itself (layout, finish,
  fittings), from what is seen only. It is used for search, so leave out
  defects (they are in the concerns) and anything belonging to the occupant,
  including their lighting.

Leave a field null rather than guess. An honest null is worth more than a
confident mistake, because these notes are checked against the agent's claims.
"""


# --- the call ---------------------------------------------------------------

def _photo_bytes(path: Path) -> bytes:
    with Image.open(path) as image:
        image = ImageOps.exif_transpose(image).convert("RGB")
        image.thumbnail((PHOTO_MAX_SIDE, PHOTO_MAX_SIDE))
        buffer = io.BytesIO()
        image.save(buffer, format="JPEG", quality=85)
    return buffer.getvalue()


def _video_mime(path: Path) -> str:
    return VIDEO_MIME_TYPES.get(path.suffix.lower()) or mimetypes.guess_type(path.name)[0] or "video/mp4"


def analyze_media(
    videos: Sequence[Path],
    photos: Sequence[Path],
    *,
    model: str = GEMINI_MEDIA_MODEL,
    resolution: str = DEFAULT_RESOLUTION,
    thinking: str = DEFAULT_THINKING,
) -> MediaAnalysis:
    """Analyse all of one listing's media in a single call."""
    if not videos and not photos:
        raise ValueError("analyze_media needs at least one video or photo")

    client = get_client()
    photos = list(photos)[:MAX_PHOTOS]
    photo_data = [_photo_bytes(p) for p in photos]
    upload = sum(p.stat().st_size for p in videos) + sum(map(len, photo_data)) > INLINE_LIMIT_BYTES

    parts: list[types.Part] = []
    uploaded: list[str] = []
    try:
        for index, video in enumerate(videos, start=1):
            parts.append(types.Part(text=f"video {index}"))
            metadata = types.VideoMetadata(fps=VIDEO_FPS)
            if upload:
                file = client.files.upload(file=str(video), config={"mime_type": _video_mime(video)})
                uploaded.append(file.name)
                file = _wait_until_active(client, file)
                parts.append(types.Part(
                    file_data=types.FileData(file_uri=file.uri, mime_type=file.mime_type),
                    video_metadata=metadata,
                ))
            else:
                parts.append(types.Part(
                    inline_data=types.Blob(data=video.read_bytes(), mime_type=_video_mime(video)),
                    video_metadata=metadata,
                ))

        for index, data in enumerate(photo_data, start=1):
            parts.append(types.Part(text=f"photo {index}"))
            parts.append(types.Part(inline_data=types.Blob(data=data, mime_type="image/jpeg")))

        response = client.models.generate_content(
            model=model,
            contents=[types.Content(role="user", parts=parts)],
            config=types.GenerateContentConfig(
                system_instruction=PROMPT,
                media_resolution=_RESOLUTIONS[resolution],
                thinking_config=types.ThinkingConfig(thinking_level=thinking),
                response_mime_type="application/json",
                response_schema=MediaAnalysis,
                temperature=0,
                # No tools are given, so automatic function calling has nothing to
                # do; left on by default, the SDK logs a warning on every run.
                automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
            ),
        )
    finally:
        for name in uploaded:
            try:
                client.files.delete(name=name)
            except Exception:
                pass  # uploads expire on their own after 48h

    try:
        return MediaAnalysis.model_validate_json(response.text or "")
    except Exception as exc:
        raise MediaAnalysisError(
            f"{model} returned a reply that does not match MediaAnalysis: {exc}"
        ) from exc


def _wait_until_active(client, file):
    while file.state.name == "PROCESSING":
        time.sleep(1)
        file = client.files.get(name=file.name)
    if file.state.name == "FAILED":
        raise MediaAnalysisError(f"Gemini could not process {file.name}: {file.error.message}")
    return file


# --- prose for the embedding ------------------------------------------------

def describe_media(media: MediaAnalysis) -> str:
    """The soft, searchable description of what the media shows.

    Defects and occupancy are left out on purpose: they belong in notes to the
    renter, not in a vector, which cannot represent "no damp".
    """
    bits: list[str] = []
    if media.summary:
        bits.append(media.summary.strip())

    unit = [
        {"new_never_occupied": "brand new, never lived in",
         "recently_renovated": "recently renovated"}.get(media.newness or ""),
        f"{media.finish_quality} finish" if media.finish_quality else None,
        f"{media.fittings_quality} fittings" if media.fittings_quality else None,
        f"{media.natural_light} natural light" if media.natural_light else None,
        media.building_form.replace("_", " ") if media.building_form else None,
        f"{media.ac_units_seen} AC units" if media.ac_units_seen else None,
    ]
    if any(unit):
        bits.append(", ".join(b for b in unit if b) + ".")

    for room in media.rooms:
        if room.room_type == "exterior":
            continue
        details = [
            room.size_impression,
            f"{room.floor.replace('_', ' ')} floor" if room.floor else None,
            f"{room.ceiling.upper() if room.ceiling in ('pop', 'pvc') else room.ceiling} ceiling"
            if room.ceiling != "not_seen" else None,
            *room.fittings,
        ]
        details = [d for d in details if d]
        name = room.room_type.replace("_", " ")
        bits.append(f"{name.capitalize()}: {', '.join(details)}." if details else f"{name.capitalize()}.")
    return " ".join(bits)


if __name__ == "__main__":
    import json
    import sys

    folder = Path(sys.argv[1] if len(sys.argv) > 1 else "listings/1")
    folder = Path(r"D:\Devspace\HavnAI\listings\2")
    videos = sorted(p for p in folder.iterdir() if p.suffix.lower() in VIDEO_MIME_TYPES)
    photos = sorted(p for p in folder.iterdir() if p.suffix.lower() in PHOTO_SUFFIXES)
    started = time.perf_counter()
    result = analyze_media(videos, photos)
    print(json.dumps(result.model_dump(exclude_none=True), indent=2, ensure_ascii=False))
    print(f"\n{len(videos)} video(s), {len(photos)} photo(s): {time.perf_counter() - started:.1f}s")
    print(f"\nembedded as: {describe_media(result)}")
