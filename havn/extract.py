"""Step 3 of the pipeline: the agent's message -> typed fields.

The message is the only source for every field. What the agent says in the
video, and any text shown on it, ride along as unverified context: the model
may use them to spot a contradiction (`context_conflicts`) and to note points a
renter might care about that footage cannot show (`other_notes`, e.g. "close to
schools"), but never to fill a field. Walk-through narration is mostly hype, and
a fact only the agent said out loud is a fact nobody wrote down.

Division of labour, and the whole point of this module:

    the model returns NUMBERS, never arithmetic.

Normalising "1.3m", "500k", "#900,000", "AL 25%", "Legal 10% + Agency 10%" and
look-alike-Unicode obfuscation is exactly the variance an LLM absorbs without
anyone enumerating it -- that enumeration is what made the old regex/cleaning
layer brittle, and every new phrasing needed a new pattern. What the model must
NOT do is compute: totals are plain Python arithmetic in havn/fees.py, because a
model quietly getting a sum wrong is a renter budgeting against a wrong number.
"""
from __future__ import annotations

import re
import unicodedata
from typing import Literal, Optional

from pydantic import BaseModel, Field, field_validator

if not __package__:
    # Run as a plain file (python havn/extract.py): put the project root on the path so
    # the `havn` package imports below resolve.
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from havn.llm.groq_client import structured_call
from havn.vocab import AREAS, PROPERTY_TYPES, property_type_guide

AreaLiteral = Literal[AREAS]  # type: ignore[valid-type]
PropertyTypeLiteral = Literal[PROPERTY_TYPES]  # type: ignore[valid-type]

# Fees an agent can name without stating an amount ("Caution TBD", "ESC TBD",
# "INSPECTION FEE Applies"). "There is a fee of unknown size" is a different
# fact from "there is no such fee", and only the first earns a confidence note.
UnstatedFee = Literal[
    "caution_fee",
    "agency_legal_pct",
    "service_charge",
    "management_fee",
    "inspection_fee",
    "other_fees",
]


def plain_letters(text: str | None) -> str | None:
    """Undo look-alike letters and drop emoji, for a field people read and geocoding searches.

    Goes by each character's Unicode name ("LATIN CAPITAL LETTER H WITH STROKE" is
    H), so there is no list of spellings to keep growing. The model is asked to do
    this too but managed it one time in three on "JÄĦÎ".
    """
    if text is None:
        return None
    letters = []
    for char in text:
        latin = re.match(r"LATIN (CAPITAL|SMALL) LETTER ([A-Z])\b", unicodedata.name(char, ""))
        if char.isascii():
            letters.append(char)
        elif latin:
            letters.append(latin[2] if latin[1] == "CAPITAL" else latin[2].lower())
        elif unicodedata.category(char)[0] in "LN":
            letters.append(char)  # another script, not an imitation we can name
        elif unicodedata.category(char)[0] == "Z":
            letters.append(" ")
    return " ".join("".join(letters).split()) or None


class Extraction(BaseModel):
    """What the agent's message says about the one house a listing is."""

    # Nullable on purpose: a message that never says what kind of home it is
    # must not make the model guess one.
    property_type: Optional[PropertyTypeLiteral] = Field(
        default=None, description="Kind of home. Null if the source does not say."
    )
    bedrooms: Optional[int] = Field(
        default=None,
        description="Bedroom count. A self-contain or studio is 1. Null if unclear.",
    )
    area: Optional[AreaLiteral] = Field(
        default=None, description="Canonical Abuja district from the allowed list"
    )
    location_raw: Optional[str] = Field(
        default=None,
        description="Location in the source's own words, including estate or landmark, "
        "e.g. 'Trademoore Estate phase 3, lugbe'. Plain letters only: look-alike "
        "characters become the letter they imitate, and emoji are dropped.",
    )

    places: list[str] = Field(
        default_factory=list,
        description="Named places inside the district that the location gives: estates, "
        "roads, named neighbourhoods; a landmark only when nothing else is named. In the "
        "source's own words, without the district, phase or plot numbers. Empty when the "
        "location is just the district.",
    )

    @field_validator("location_raw")
    @classmethod
    def _plain_location(cls, value: str | None) -> str | None:
        return plain_letters(value)

    @field_validator("places")
    @classmethod
    def _plain_places(cls, value: list[str]) -> list[str]:
        cleaned = [plain_letters(name) for name in value]
        return list(dict.fromkeys(name for name in cleaned if name))

    rent: Optional[float] = Field(default=None, description="Annual rent in naira")
    caution_fee: Optional[float] = Field(default=None, description="Naira")
    agency_legal_pct: Optional[float] = Field(
        default=None,
        description="Combined agency+legal percentage of rent, as a number: 25 for "
        "'A/L 25%'. If agency and legal are listed separately, return their SUM "
        "('Legal 10% + Agency 10%' -> 20).",
    )
    service_charge: Optional[float] = Field(
        default=None, description="Service charge in naira ('SC', 'ESC')"
    )
    management_fee: Optional[float] = Field(
        default=None,
        description="Management fee, kept separate from service charge. Naira, "
        "unless management_fee_is_percent is true.",
    )
    management_fee_is_percent: bool = Field(
        default=False,
        description="True when the management fee is stated as a % of rent "
        "('Management fee 5%'), in which case management_fee is 5.",
    )
    inspection_fee: Optional[float] = Field(default=None, description="Naira")
    other_fees: Optional[float] = Field(
        default=None,
        description="Sum in naira of every charge that fits none of the fields "
        "above (security levy, PVC, and so on). Null if there are none.",
    )
    other_fees_note: Optional[str] = Field(
        default=None,
        description="What other_fees is made of, in the agent's own words, "
        "e.g. 'security levy 100k'",
    )
    other_fees_recurring: bool = Field(
        default=False,
        description="True when the charges in other_fees are periodic rather than "
        "one-off at move-in.",
    )
    stated_total_package: Optional[float] = Field(
        default=None,
        description="A total the agent states themselves, in naira, e.g. "
        "'TOTAL PACKAGE 5,600,000'. Null unless the source actually states one.",
    )
    unstated_fees: list[UnstatedFee] = Field(
        default_factory=list,
        description="Fees the source names without giving an amount ('Caution TBD', "
        "'ESC TBD', 'INSPECTION FEE Applies'). Leave the fee's own field null and "
        "name it here.",
    )

    eligibility_notes: Optional[str] = Field(
        default=None,
        description="Explicit constraints on who may rent, e.g. 'female client "
        "needed'. Record verbatim; never drop it.",
    )
    features: list[str] = Field(
        default_factory=list,
        description="Soft selling points in plain words: 'serene environment', "
        "'own gate', 'wardrobe', 'running water', 'kitchen cabinet to be installed'",
    )
    ambiguities: list[str] = Field(
        default_factory=list,
        description="Anything genuinely unclear or self-contradictory in the source. "
        "Do not invent a value to fill a gap -- report the gap here instead.",
    )
    context_conflicts: list[str] = Field(
        default_factory=list,
        description="Hard facts (rent, a fee, bedrooms, type, location) where the "
        "video context contradicts the message, citing both: 'Message says rent "
        "1.5m; the agent says 1.2m in the video.' Empty if there is no context.",
    )
    other_notes: list[str] = Field(
        default_factory=list,
        description="Points from the video context only that could matter to a "
        "renter and that footage cannot show, worded as the agent's claim: 'Agent "
        "says it is close to schools and a supermarket.' No hype, nothing already "
        "in the message. Empty if there is no context.",
    )


SYSTEM_PROMPT = """You extract structured rental data from Nigerian (Abuja) property listings.

Return numbers, never arithmetic. Every money field is a plain number of naira
and every percentage field is a plain number of percent. Do not total anything,
do not apply a percentage to the rent, do not add fees together beyond what
`other_fees` asks for: the totals are computed downstream in code.

Normalise as you read:
- "4m" -> 4000000, "2.5m" -> 2500000, "500k" -> 500000, "50K" -> 50000.
- "#900,000", "N900,000" and "₦900,000" all mean 900000; #, N and ₦ are all
  the naira mark here.
- "A/L", "AL", "A&L" and "Agent/Legal" all mean the combined agency+legal
  percentage. Separate lines are summed: "Legal 10%" + "Agency 10%" -> 20.
- "SC" and "ESC" both mean service charge. A management fee is NOT a service
  charge; keep it in its own field.
- Listing text is often deliberately obfuscated with look-alike Unicode
  ("MÂŚŠÏVĚ 1BĒÐŘÓÒMs for ŘÉÑŤ" is "MASSIVE 1BEDROOM for RENT") or padded with
  emoji. Read straight through it.

Rules:
- If the location names a district on the allowed list, `area` is exactly that district. Copy the name; do not pick a similar-looking one.
- `area` is the canonical Abuja district the property sits in, and it is what
  every filtered search matches on, so work it out whenever the source gives you
  anything to work with. Agents write estates and landmarks far more often than
  district names, and often obfuscated: "JAHI" (however it is spelled) is Jahi,
  "trade more estate phase 3, lugbe" and "peace village Catholic Church" are
  both Lugbe. Leave `area` null only when the source names no location at all.
  `location_raw` keeps the source's own words, not the district: do not correct,
  expand or tidy them. But write it in plain letters A-Z only, never copying a
  look-alike character or emoji, because renters read this field and geocoding
  searches on it. A source that writes "ĞÄŔĶÏ 📍📍" gives `location_raw` "GARKI".
- `places` names the places inside the district that the location gives, so
  what is known about each can be looked up: estates, roads and streets, named
  neighbourhoods. Use the source's words without the district, phase or plot
  numbers. A landmark counts only when nothing else is named. A location that is
  just the district gives an empty list. For example:
  "Seman Estate behind Dunamis church Lugbe airport road" -> ["Seman Estate", "airport road"]
  "directly behind Lugbe ShopRite" -> ["ShopRite"]
  "Gwarinpa Extension by Mabglobal Estate" -> ["Gwarinpa Extension", "Mabglobal Estate"]
  "Apo Resettlement, zone E extension" -> ["Apo Resettlement", "zone E extension"]
  "WUYE" -> []
- `property_type` is the kind of home, never its size; the bedroom count goes in
  `bedrooms`. Choose the type whose wordings fit the listing:
{property_types}
  `self_contain` is one room with its own bathroom and no separate sitting room.
  A flat of any size is `flat`, with the size in `bedrooms`: "1 BEDROOM" and "one
  bedroom apartment" are `flat` with 1. A room and parlour that does not say
  whether its toilet and bathroom are private is `flat` with 1, and that doubt
  goes in `ambiguities`.
- Extract only what is stated. Never infer a price, a fee or a bedroom count
  that is not there. A missing field is null, and the gap goes in `ambiguities`.
- A fee named without an amount ("Caution TBD", "ESC TBD", "INSPECTION FEE
  Applies") keeps a null field and is named in `unstated_fees`.
- Every charge in the message lands somewhere. A charge that fits none of the
  named fee fields ("Security Levy 100k", "development levy", "water bill")
  goes in `other_fees`, with its wording in `other_fees_note`. Dropping a
  charge understates what the renter pays to move in.
- A self-contain, selfcon or studio has 1 bedroom.

Video context:
- The input may end with UNVERIFIED VIDEO CONTEXT: what the agent says in the
  walk-through and any text shown on it. It is never a source for a field, even
  one the message leaves empty. Every field, `features` included, comes
  from the message alone: if only the video mentions the ACs, the wardrobe or
  a fee, it is not in the extraction.
- Where it contradicts the message on a hard fact, say so in
  `context_conflicts`. Do not decide which is right.
- `other_notes` is ONLY for what a camera cannot show: surroundings (near
  schools, shops, the main road), water supply, power, security, that it is
  newly built, that others are interested. Word each as the agent's claim:
  "Agent says ...". Leave out rooms, fittings, appliances and finish (the
  footage is checked for those separately), hype ("beautiful", "really
  standard", "you will love it"), and anything the message already says.
""".replace("{property_types}", property_type_guide())


def extract_from_text(
    text: str,
    *,
    speech: str | None = None,
    on_screen_text: str | None = None,
) -> Extraction:
    """Extract one listing's message, with the video's words as unverified context."""
    sections = [f"[agent's WhatsApp message]\n{text}"]
    if speech or on_screen_text:
        sections.append(
            "[UNVERIFIED VIDEO CONTEXT - not a source for any field]\n"
            f"Spoken in the video:\n{speech or '(nothing)'}\n\n"
            f"Text shown in the media:\n{on_screen_text or '(none)'}"
        )
    user_content = "\n\n".join(sections)
    return structured_call(
        [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_content},
        ],
        Extraction,
    )


if __name__ == "__main__":
    schema = Extraction.model_json_schema()
    print(schema)