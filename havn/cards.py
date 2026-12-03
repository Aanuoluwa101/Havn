"""Property cards: what a renter sees for each home, built in code.

The agent writes a marker, [[H14]], where a home goes, and `render` swaps each
marker for its card. Code builds the card, not the model: every figure comes
straight from the row, the layout never varies, and `ensure_cards` adds the card
of any home a search returned that the reply left out, so a matching home is
never hidden.

The card, in this order (decided November 2026): title, rent and move-in
breakdown, the video, the media summary, fee heads-ups, then what the landlord
requires and what the listing does not say. What the footage shows room by
room, and any defects, stays off the card: the renter can watch the video, and
the agent describes it only when asked.

`messages` stores replies with their markers, not the cards: replaying five
cards every turn would outgrow Groq's per-minute quota. So a card is rendered
when it is displayed, from the row as it is then.
"""
from __future__ import annotations

import html
import re
from decimal import Decimal
from typing import Any

from sqlalchemy import select

from havn.db import session_scope
from havn.models import Property

MARKER = re.compile(r"\[\[\s*#?[Hh]?(\d+)\s*\]\]")
MAX_PHOTOS = 4  # shown only when there is no video
_NUMBER_WORDS = {1: "One", 2: "Two", 3: "Three", 4: "Four", 5: "Five", 6: "Six"}


def naira(value: Any) -> str | None:
    return None if value is None else f"₦{Decimal(str(value)):,.0f}"


def title(prop: Property) -> str:
    """'One-bedroom flat at Aleita, Lugbe'; 'Self-contain in Jahi' when no place was picked."""
    beds = f"{_NUMBER_WORDS.get(prop.bedrooms, prop.bedrooms)}-bedroom " if prop.bedrooms else ""
    kind = {
        "self_contain": "self-contain",
        "boys_quarters": "boys' quarters (BQ)",
        "shared": "shared apartment",
        "flat": f"{beds}flat",
        "bungalow": f"{beds}bungalow",
        "duplex": f"{beds}duplex",
    }.get(prop.property_type, f"{beds}home")
    kind = kind[0].upper() + kind[1:]
    place = (prop.places or [None])[0]
    where = ", ".join(part for part in (place, prop.area) if part)
    return f"{kind} {'at' if place else 'in'} {where}" if where else kind


def fee_notes(prop: Property) -> list[str]:
    """The card's heads-ups: fees only. What recurs, what has no amount, the agent's own total."""
    confidence = prop.confidence_notes or {}
    notes = list(confidence.get("fee_exclusions") or [])
    if confidence.get("stated_total_check"):
        notes.append(confidence["stated_total_check"])
    return notes


def _move_in_parts(prop: Property) -> list[dict]:
    """The one-off fees inside the move-in total, each {"label", "amount"}."""
    parts = []
    if prop.caution_fee:
        parts.append({"label": "Caution fee", "amount": naira(prop.caution_fee)})
    if prop.agency_legal_pct is not None and prop.rent is not None:
        pct = Decimal(str(prop.agency_legal_pct))
        parts.append({"label": f"Agency & legal ({float(pct):g}% of rent)",
                      "amount": naira(Decimal(str(prop.rent)) * pct / 100)})
    if prop.inspection_fee:
        parts.append({"label": "Inspection fee", "amount": naira(prop.inspection_fee)})
    if prop.other_fees and not prop.other_fees_recurring:
        note = f" ({prop.other_fees_note})" if prop.other_fees_note else ""
        parts.append({"label": f"Other fees{note}", "amount": naira(prop.other_fees)})
    return parts


def card_data(prop: Property) -> dict:
    """One home's card as plain data, in display order. The web app renders it; `card` is the markdown form."""
    video = (prop.video_urls or [None])[0]
    return {
        "ref": f"H{prop.code}",
        "title": title(prop),
        "rent": naira(prop.rent),
        "move_in_total": naira(prop.total_move_in_cost),
        "move_in_parts": _move_in_parts(prop),
        "video_url": video,
        "photo_urls": [] if video else (prop.photo_urls or [])[:MAX_PHOTOS],
        "summary": ((prop.media_tags or {}).get("summary") or "").strip() or None,
        "heads_up": fee_notes(prop),
        "eligibility": prop.eligibility_notes,
        "not_stated": [label for label, value in (("type", prop.property_type), ("bedrooms", prop.bedrooms),
                                                  ("rent", prop.rent)) if value is None],
    }


# Capped by height, not width: the seed videos are portrait phone footage, and
# width 100% made a player taller than the chat window. The attribute is a
# fallback for any display that drops inline styles.
FOOTAGE_HEIGHT_PX = 360
_FOOTAGE_STYLE = f"max-height:{FOOTAGE_HEIGHT_PX}px;max-width:100%;width:auto;height:auto"


def _footage(data: dict) -> str:
    if data["video_url"]:
        src = html.escape(data["video_url"], quote=True)
        return (f'<video src="{src}" controls preload="metadata" height="{FOOTAGE_HEIGHT_PX}" '
                f'style="{_FOOTAGE_STYLE}"></video>')
    return " ".join(
        f'<img src="{html.escape(url, quote=True)}" alt="photo {i}" height="{FOOTAGE_HEIGHT_PX}" '
        f'style="{_FOOTAGE_STYLE}">'
        for i, url in enumerate(data["photo_urls"], 1)
    )


def card(prop: Property) -> str:
    """One home as markdown, the video embedded as HTML (for the Gradio page and the CLI)."""
    data = card_data(prop)
    fees = [f"- **Rent/year:** {data['rent'] or 'not stated'}",
            f"- **Move-in total:** {data['move_in_total'] or 'not stated'}"]
    fees += [f"  - {part['label']} {part['amount']}" for part in data["move_in_parts"]]
    parts = [f"**{data['ref']} · {data['title']}**", "\n".join(fees)]
    if footage := _footage(data):
        parts.append(footage)
    if data["summary"]:
        parts.append(data["summary"])
    if data["heads_up"]:
        parts.append("**Heads-up:**\n" + "\n".join(f"- {note}" for note in data["heads_up"]))
    if data["eligibility"]:
        parts.append(f"**Landlord's condition:** {data['eligibility']}")
    if data["not_stated"]:
        parts.append(f"**Not stated in the listing:** {', '.join(data['not_stated'])}")
    return "\n\n".join(parts)


# A line led by a marker, with no second marker on it (that line is left alone).
_MARKER_LINE = re.compile(r"^([ \t]*\[\[[^\]\n]*\]\])(?![^\n]*\[\[)[^\n]*$", re.MULTILINE)


def markers_alone(text: str) -> str:
    """A line that starts with a marker keeps only the marker: the card says the rest.

    The model imitates its own history: when replayed replies carried a summary
    line after each marker, it wrote one too, and the renter saw it under the card.
    """
    return _MARKER_LINE.sub(r"\1", text)


def ensure_cards(reply: str, refs: list[str]) -> str:
    """Add a marker for every returned home ('H14') the reply has no marker for.

    They go right after the reply's last card, so a closing line ("want the area
    notes?") stays last; at the end when the reply placed no card at all.
    """
    reply = markers_alone(reply)
    markers = list(MARKER.finditer(reply))
    shown = {int(m.group(1)) for m in markers}
    missing = [ref for ref in dict.fromkeys(refs) if int(ref.lstrip("Hh")) not in shown]
    if not missing:
        return reply
    added = "".join(f"\n\n[[{ref}]]" for ref in missing)
    cut = markers[-1].end() if markers else len(reply.rstrip())
    return reply[:cut] + added + reply[cut:]


def brief(prop: Property) -> str:
    """One line for the model about a home already shown: enough for "the Von Road one" or "the cheapest"."""
    return (f"H{prop.code} · {title(prop)} · rent {naira(prop.rent) or 'not stated'}"
            f" · move-in {naira(prop.total_move_in_cost) or 'not stated'}")


def _built(text: str, build) -> dict[int, Any]:
    """build(row) for every home the text has a marker for, in one query."""
    codes = {int(code) for code in MARKER.findall(text)}
    if not codes:
        return {}
    with session_scope() as session:
        return {prop.code: build(prop)
                for prop in session.execute(select(Property).where(Property.code.in_(codes))).scalars()}


def segments(text: str) -> list[dict]:
    """For the web app: the reply as {"type": "text", "text"} and {"type": "home", "home": card_data}, in order.

    The same rules as `render`: a repeated marker, or one with no such home, becomes plain "H14".
    """
    text = markers_alone(text)
    homes = _built(text, card_data)
    out: list[dict] = []
    pending, done, pos = "", set(), 0
    for match in MARKER.finditer(text):
        code = int(match.group(1))
        pending += text[pos:match.start()]
        pos = match.end()
        if code in homes and code not in done:
            done.add(code)
            if pending.strip():
                out.append({"type": "text", "text": pending.strip()})
            pending = ""
            out.append({"type": "home", "home": homes[code]})
        else:
            pending += f"H{code}"
    pending += text[pos:]
    if pending.strip():
        out.append({"type": "text", "text": pending.strip()})
    return out


def _expand(text: str, build) -> str:
    """Swap each [[H14]] for build(row), all rows in one query. A repeat, or no such row, becomes 'H14'."""
    built = _built(text, build)
    if not built and not MARKER.search(text):
        return text
    done: set[int] = set()

    def swap(match: re.Match) -> str:
        code = int(match.group(1))
        if code in done or code not in built:
            return f"H{code}"
        done.add(code)
        return built[code]

    return MARKER.sub(swap, text)


def render(text: str) -> str:
    """For the renter: each [[H14]] becomes its full card."""
    text = markers_alone(text)  # also cleans replies saved before the model stopped copying
    return re.sub(r"\n{3,}", "\n\n", _expand(text, lambda prop: f"\n\n{card(prop)}\n\n")).strip()


def shown_homes_note(history: list[dict]) -> str | None:
    """A note listing every home shown so far, one brief line each, read from the rows now.

    Tool results are not replayed, so bare markers in history would leave the
    next turn knowing nothing of what they were. The lines go in a separate
    note, not into the replayed replies: the model copies the shape of its own
    past replies. About 25 tokens a home, where cards would outgrow the quota.
    """
    codes = list(dict.fromkeys(int(code) for m in history if m["role"] == "assistant"
                               for code in MARKER.findall(m["content"])))
    if not codes:
        return None
    with session_scope() as session:
        lines = {prop.code: brief(prop)
                 for prop in session.execute(select(Property).where(Property.code.in_(codes))).scalars()}
    listed = [lines[code] for code in codes if code in lines]
    return "Homes already shown in this chat, for reference (do not copy this format):\n" + "\n".join(listed)
