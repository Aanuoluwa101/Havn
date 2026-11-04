"""Experiment: one Gemini call over a whole walk-through video.

Gemini takes the video with its audio, so a single call replaces audio
extraction, Whisper, keyframing, the vision call and the narration extraction.

Why the first version was slow: almost none of it was our code. gemini-3.8-flash
was overloaded (a one-word text reply took 160s), and the SDK retries 503s
silently, so overload looked like a slow model. On top of that:
  - the Files API adds an upload plus a PROCESSING poll; every seed video is
    small enough to send inline instead,
  - default media resolution and 1 fps spend tokens a walk-through doesn't need,
  - free-text output with default thinking generates far more than a schema.

    python gemini_code.py listings/1/1.mp4
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

from google import genai
from google.genai import types
from pydantic import BaseModel, Field

from havn.config import GEMINI_VIDEO_MODEL, load_settings
from havn.extract import ExtractedUnit
from havn.vision import VisualTags

# Inline requests cap at 20 MB, and inline bytes travel base64-encoded (+33%).
_INLINE_LIMIT_BYTES = 14 * 1024 * 1024

# Walk-throughs pan slowly; one frame every two seconds still catches each room.
_FPS = 0.5


class VideoExtraction(BaseModel):
    """STATED facts reuse the text extraction schema, SEEN facts the vision one,
    so this result can feed fees.py and confidence.py unchanged."""

    units: list[ExtractedUnit]
    observed: VisualTags
    ambiguities: list[str] = Field(default_factory=list)


SYSTEM_PROMPT = """You extract structured rental data from Nigerian (Abuja) property
listing videos. You receive one video: the agent's walk-through, with its audio,
any on-screen text (captions, overlays, price cards) and the visuals. Treat it
as ONE property and return one structured record.

There are two kinds of evidence, and you keep them apart:
- STATED: what the agent says aloud or writes on screen (price, fees, location,
  bedroom count, property type, features).
- SEEN: what you can actually observe in the frames.
Stated fields come only from STATED evidence. Observed fields come only from
SEEN evidence. Never fill a stated field from what you see, or an observed
field from what the agent claims. The two are cross-checked downstream, so a
disagreement between them is useful information: report both and note the
mismatch in `ambiguities`. Do not reconcile them yourself.

## Money and numbers
Return numbers, never arithmetic. Every money field is a plain number of naira
and every percentage field is a plain number of percent. Do not total anything,
do not apply a percentage to the rent, do not add fees together beyond what
`other_fees` asks for: the totals are computed downstream in code.

Normalise as you read or hear:
- "4m" / "four million" -> 4000000, "2.5m" -> 2500000, "500k" -> 500000,
  "50K" -> 50000.
- "#900,000", "N900,000", "₦900,000" and spoken "nine hundred thousand naira"
  all mean 900000; #, N and ₦ are all the naira mark here.
- "A/L", "AL", "A&L" and "Agent/Legal" all mean the combined agency+legal
  percentage. Separate lines are summed: "Legal 10%" + "Agency 10%" -> 20.
- "SC" and "ESC" both mean service charge. A management fee is NOT a service
  charge; keep it in its own field.
- Agents speak in Nigerian English and Pidgin and may mix in Hausa, Igbo or
  Yoruba. Interpret numbers and fees in that context. If speech is unclear or
  inaudible, treat the value as unstated; never guess a number.
- On-screen text is often obfuscated with look-alike Unicode ("MÂŚŠÏVĚ
  1BĒÐŘÓÒMs for ŘÉÑŤ" is "MASSIVE 1BEDROOM for RENT") or padded with emoji.
  Read straight through it.
- If speech and on-screen text give conflicting values for the same field,
  return the on-screen value only if it is clearly the final figure; otherwise
  leave the field null and describe the conflict in `ambiguities`.

## Stated-data rules
- `area` is the canonical Abuja district the property sits in, and it is what
  every filtered search matches on, so work it out whenever the source gives you
  anything to work with. Agents name estates and landmarks far more often than
  district names, and spell or pronounce them loosely: "JAHI" (however it is
  spelled or said) is Jahi; "trade more estate phase 3, lugbe" and "peace
  village Catholic Church" are both Lugbe. Leave `area` null only when the
  video names no location at all. Do not infer `area` from the visuals.
  `location_raw` keeps whatever the agent actually said or wrote, verbatim.
- Pick the most specific `property_type` the agent's words support: a listing
  headed "1 BEDROOM" is `one_bedroom`, not `flat_apartment`. "selfcon",
  "sefcon", "self con" and "self contain" are all `self_contain`.
- Extract only what is stated. Never infer a price, a fee or a bedroom count
  that is not there. A missing field is null, and the gap goes in `ambiguities`.
- A fee named without an amount ("Caution TBD", "ESC TBD", "inspection fee
  applies") keeps a null field and is named in `unstated_fees`.
- A self-contain, selfcon or studio has 1 stated bedroom.
- `bedrooms_stated` is the agent's claim only. Null if the agent never says.
- Return exactly ONE entry in `units` for a video about one property, however
  many fee lines it carries. Return several only when the agent states a count
  of separate units ("2 units of selfcon available" -> two entries), and say so
  in `unit_note` on each.

## Observed-data rules
Report only observations you are confident of, and leave a field null rather
than guessing. Judge the whole walk-through as one property, not as separate
clips.
- `bedrooms_visible` counts distinct bedrooms you can actually distinguish
  across the video. The same room revisited or shown from two angles is one
  bedroom. Count only rooms you can tell are bedrooms (bed, wardrobe, clear
  function), not closed doors or unidentified rooms. An honest null is far
  more useful than a guess, because this count is checked against
  `bedrooms_stated`.
- Tag other visible features (kitchen, bathrooms, parking, compound, fencing,
  tiling, ceiling, fittings, power or water provisions) only when clearly
  shown.
- Judge finish quality against ordinary Abuja rental stock, not luxury
  listings.
- Do not use the audio to decide what you see. If the agent says "three
  bedrooms" but you can distinguish only two, `bedrooms_stated` is 3,
  `bedrooms_visible` is 2, and the gap goes in `ambiguities`.
"""


def get_client() -> genai.Client:
    # Two attempts, not the SDK default: an overloaded model should fail fast
    # and visibly rather than burn minutes in silent backoff.
    return genai.Client(
        api_key=load_settings().gemini_api_key,
        http_options=types.HttpOptions(
            retry_options=types.HttpRetryOptions(attempts=2)
        ),
    )


def _video_part(client: genai.Client, video_path: Path) -> tuple[types.Part, str | None]:
    """Inline when small enough; Files API otherwise. Returns (part, uploaded_name)."""
    metadata = types.VideoMetadata(fps=_FPS)
    if video_path.stat().st_size <= _INLINE_LIMIT_BYTES:
        blob = types.Blob(data=video_path.read_bytes(), mime_type="video/mp4")
        return types.Part(inline_data=blob, video_metadata=metadata), None

    uploaded = client.files.upload(file=str(video_path))
    while uploaded.state.name == "PROCESSING":
        time.sleep(1)
        uploaded = client.files.get(name=uploaded.name)
    if uploaded.state.name == "FAILED":
        raise RuntimeError(f"Video processing failed: {uploaded.error.message}")
    part = types.Part(
        file_data=types.FileData(file_uri=uploaded.uri, mime_type=uploaded.mime_type),
        video_metadata=metadata,
    )
    return part, uploaded.name


def analyze_video(video_path: Path, *, model: str = GEMINI_VIDEO_MODEL) -> VideoExtraction:
    client = get_client()
    part, uploaded_name = _video_part(client, video_path)
    try:
        response = client.models.generate_content(
            model=model,
            contents=[part],
            config=types.GenerateContentConfig(
                system_instruction=SYSTEM_PROMPT,
                media_resolution=types.MediaResolution.MEDIA_RESOLUTION_LOW,
                thinking_config=types.ThinkingConfig(thinking_level="low"),
                response_mime_type="application/json",
                response_schema=VideoExtraction,
                temperature=0,
            ),
        )
    finally:
        if uploaded_name:
            client.files.delete(name=uploaded_name)
    return VideoExtraction.model_validate_json(response.text)


if __name__ == "__main__":
    video = Path(sys.argv[1] if len(sys.argv) > 1 else "listings/9/9.mp4")
    model = sys.argv[2] if len(sys.argv) > 2 else GEMINI_VIDEO_MODEL
    started = time.perf_counter()
    result = analyze_video(video, model=model)
    out_path = video.with_suffix(".json")
    out_path.write_text(result.model_dump_json(indent=2, exclude_none=True), encoding="utf-8")
    print(f"{model} on {video.name}: {time.perf_counter() - started:.1f}s -> {out_path}")

    # how the bathroom looks. what are the things you can find inside 
    # what kind and color of lights it uses
    # kind of doors, air conditioner etc
    # painting of the house
    # perhaps the quality of the things found in the house too. e.g what kind of water cistern is there etc
    # how large each part of the house looks
     # i think it should always metntion what kind of ceiling if it can see one



    #2 video. mistook the room of a self_contain for a sitting room and mislabeled it as flat_apartment
    #1 video.says "rubbish in the apartment" when the video doesn't even show the exterior of the building except maybe for what was seen through the windows which is not even clear cause it was far and even looks clean
      # mabye what it mistook for rubbish were things like cartons and other packagin materials inside the house cause the house was stil being finished and work was ongoing

    # 5 video wonder where it saw a gated compund - It proably deduced that from the fence cause that's the only thing visible from the video
    # 6 video - The house had someone living inside, and the person used these blue lights in their bedroom. So I'm confused that it's so unfinished plumbing and damp. Maybe damp from the bedroom, but not exactly damp per se, because it's a bedroom, like, you know, maybe the floor was wet and all like that. I don't know if that is what is interpreted as damp.
   
