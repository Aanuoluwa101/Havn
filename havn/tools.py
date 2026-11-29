"""The chat agent's tools: `search_properties` and `get_property_details`.

Plain functions over already-processed rows. Nothing here analyses media,
geocodes or embeds a property -- the only model call is `embed_query` on the
renter's soft preferences, which is a query, not a property.

Two rules from CLAUDE.md shape everything below:

- Advisory signals annotate, they never filter. A row whose hard field is
  unknown (no bedrooms, no rent) is *included* with a `not_stated` note rather
  than dropped by a NULL comparison in SQL, which is where a silent drop would
  otherwise happen.
- Python computes, the model only quotes. Every naira figure the agent might
  repeat -- including agency/legal as an amount -- is worked out here.

Properties are referred to by `ref`, "H" plus the row's `code` ("H14"): short
enough for a renter to type, and the same in every chat. Only the text of the
conversation is replayed, so the refs written into the agent's replies are what
lets "the second one" resolve on a later turn.
"""
from __future__ import annotations

import re
from decimal import Decimal
from typing import Literal, Optional

from pydantic import BaseModel, Field
from sqlalchemy import func, or_, select

if not __package__:
    # Run as a plain file (python havn/tools.py): put the project root on the path so
    # the `havn` package imports below resolve.
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from havn.cards import fee_notes, naira, title
from havn.db import session_scope
from havn.embedding import embed_query
from havn.extract import AreaLiteral, PropertyTypeLiteral
from havn.models import AreaProfile, Property
from havn.places import TOPICS, area_hint, get_profile, profile_view
from havn.vocab import matching_types, property_type_guide

TopicLiteral = Literal[TOPICS]  # type: ignore[valid-type]

# "H14", "h14", "#H14" or a bare "14": all the same home.
_REF_PATTERN = re.compile(r"^#?h?(\d+)$")


class ToolError(ValueError):
    """A problem the model can fix by calling again differently; its text goes back to it."""


# --- arguments ---------------------------------------------------------------

class SearchArgs(BaseModel):
    areas: list[AreaLiteral] = Field(
        default_factory=list,
        description="Districts the renter will accept. Empty means anywhere.",
    )
    property_types: list[PropertyTypeLiteral] = Field(
        default_factory=list,
        description="Only when the renter names a kind of home. '2-bed' is "
        "bedrooms, not a type; 'a house', 'a place' or 'anywhere to live' is any "
        "kind of home, so leave this empty unless they say bungalow or duplex. Pick "
        "by the renter's wording, setting bedrooms where a wording implies a "
        "size:\n" + property_type_guide(),
    )
    min_bedrooms: Optional[int] = Field(default=None, ge=0)
    max_bedrooms: Optional[int] = Field(default=None, ge=0)
    max_rent: Optional[float] = Field(
        default=None,
        description="Yearly rent ceiling in naira. The default reading of a budget.",
    )
    max_move_in_total: Optional[float] = Field(
        default=None,
        description="Ceiling on the total payable to move in, in naira. Only when "
        "the renter says the budget is all-in or upfront.",
    )
    soft_preferences: Optional[str] = Field(
        default=None,
        description="What the renter would like but did not make a condition, in "
        "their words: 'modern finish, lots of light, quiet'.",
    )
    like_ref: Optional[str] = Field(
        default=None, description="Rank by similarity to this property: 'more like H14'."
    )
    exclude_refs: list[str] = Field(
        default_factory=list, description="Properties already shown, when the renter asks for others."
    )
    limit: int = Field(default=5, ge=1, le=10)


class DetailsArgs(BaseModel):
    ref: str = Field(description="The property's ref, e.g. 'H14'")


class AreaArgs(BaseModel):
    area: AreaLiteral = Field(description="The district.")
    places: list[str] = Field(
        default_factory=list,
        description="Places in the district to look up: a home's places from its "
        "area_info, or the known_places name matching one the renter typed. "
        "Empty for the district alone.",
    )
    topics: list[TopicLiteral] = Field(
        default_factory=list, description="Only these topics, when the renter asked about one. Empty for all."
    )


# --- helpers -----------------------------------------------------------------

def ref_of(prop: Property) -> str:
    return f"H{prop.code}"


def parse_ref(ref: str) -> int:
    """'h14' -> 14. Raises ToolError on anything that is not a ref."""
    match = _REF_PATTERN.match(ref.strip().lower())
    if not match:
        raise ToolError(f"{ref!r} is not a property ref; refs look like 'H14'.")
    return int(match.group(1))


def _ref_filter(ref: str):
    return Property.code == parse_ref(ref)


_naira = naira


def _media(prop: Property) -> dict:
    return prop.media_tags or {}


def _type_label(prop: Property) -> str | None:
    return prop.property_type.replace("_", " ") if prop.property_type else None


def footage_concerns(prop: Property) -> list[str]:
    """Defects the footage clearly shows, for when the renter asks what the home is like.

    Not on the card and never volunteered: the renter can watch the video. A
    whitelist, like the card's fee notes (cards.fee_notes): `possible` defects
    are unconfirmed and stay with the human at review.

    Reads `media_tags` as a plain dict, not through MediaAnalysis: that schema
    keeps changing, and a stored row that no longer validates must not quietly
    lose its defects.
    """
    media = _media(prop)
    notes: list[str] = []

    concerns = [c for room in media.get("rooms") or [] for c in room.get("concerns") or []]
    concerns += media.get("unit_concerns") or []
    for concern in concerns:
        if concern.get("certainty") == "clear":
            notes.append(
                f"Visible in the footage: {concern.get('issue')} -- "
                f"{concern.get('evidence')} ({concern.get('source')})"
            )

    if media.get("agent_claims_new") and media.get("newness") == "previously_occupied":
        evidence = media.get("newness_evidence")
        notes.append(
            "The agent says it is new, but the footage shows signs of previous "
            "occupation" + (f": {evidence}" if evidence else ".")
        )
    return notes


def _drop_empty(data: dict) -> dict:
    return {key: value for key, value in data.items() if value not in (None, [], "")}


# --- search_properties -------------------------------------------------------

def _not_stated(prop: Property, args: SearchArgs) -> list[str]:
    """Hard criteria this row was let through on because the listing is silent."""
    checks = [
        (args.areas, prop.area, "area"),
        (args.property_types, prop.property_type, "property type"),
        (args.min_bedrooms is not None or args.max_bedrooms is not None, prop.bedrooms, "bedrooms"),
        (args.max_rent is not None, prop.rent, "rent"),
        (args.max_move_in_total is not None, prop.total_move_in_cost, "move-in total"),
    ]
    return [label for used, value, label in checks if used and value is None]


def _card(prop: Property, args: SearchArgs, profiles: dict | None = None) -> dict:
    """What the agent sees of a result. The renter sees the full card (havn/cards.py)."""
    return _drop_empty({
        "ref": ref_of(prop),
        "title": title(prop),
        "location": prop.location_raw,
        "rent_per_year": _naira(prop.rent),
        "move_in_total": _naira(prop.total_move_in_cost),
        "summary": _media(prop).get("summary"),
        "eligibility": prop.eligibility_notes,
        "not_stated": _not_stated(prop, args),
        "area_info": area_hint((profiles or {}).get(prop.area), prop.area, getattr(prop, "places", None)),
    })


def _filters(args: SearchArgs, types: bool = True) -> list:
    """The WHERE clauses for the hard criteria; `types=False` leaves out the type filter."""
    filters = []
    if args.areas:
        filters.append(or_(Property.area.in_(args.areas), Property.area.is_(None)))
    if types and args.property_types:
        filters.append(
            or_(Property.property_type.in_(matching_types(args.property_types)), Property.property_type.is_(None))
        )
    if args.min_bedrooms is not None:
        filters.append(or_(Property.bedrooms >= args.min_bedrooms, Property.bedrooms.is_(None)))
    if args.max_bedrooms is not None:
        filters.append(or_(Property.bedrooms <= args.max_bedrooms, Property.bedrooms.is_(None)))
    if args.max_rent is not None:
        filters.append(or_(Property.rent <= args.max_rent, Property.rent.is_(None)))
    if args.max_move_in_total is not None:
        filters.append(
            or_(Property.total_move_in_cost <= args.max_move_in_total, Property.total_move_in_cost.is_(None))
        )
    filters += [~_ref_filter(ref) for ref in args.exclude_refs]
    return filters


def other_types_note(counts: dict[str, int]) -> dict:
    """Says what an empty typed search would have found with no type: 'none' must not read as 'nothing here'."""
    return {
        "other_types_matching": {kind.replace("_", " "): n for kind, n in sorted(counts.items())},
        "meaning": "No home of the types asked for; these other types match every other "
        "criterion. Tell the renter, and offer them.",
    }


def search_properties(args: SearchArgs) -> dict:
    """Hard criteria in WHERE, soft preferences as a vector ranking.

    Each hard filter also admits NULL, so an unknown is shown and labelled
    rather than dropped. A typed search that finds nothing also says which other
    types would match: in November 2026 the agent read "houses in Dawaki" as
    bungalows and duplexes, found none, and told the renter Dawaki had nothing,
    with four flats listed there.
    """
    statement = select(Property).where(*_filters(args))

    with session_scope() as session:
        query_vector = None
        if args.like_ref:
            example = session.execute(select(Property).where(_ref_filter(args.like_ref))).scalars().first()
            if example is None:
                raise ToolError(f"No property has the ref {args.like_ref}.")
            if example.embedding is None:
                raise ToolError(f"{args.like_ref} has no embedding to compare against.")
            query_vector = list(example.embedding)
            statement = statement.where(Property.id != example.id)
        elif args.soft_preferences:
            query_vector = embed_query(args.soft_preferences)

        if query_vector is not None:
            # Postgres sorts NULL last on ASC, so unembedded rows still show, just last.
            statement = statement.order_by(Property.embedding.l2_distance(query_vector))
        else:
            statement = statement.order_by(Property.rent.asc().nulls_last())

        rows = session.execute(statement.limit(args.limit)).scalars().all()
        areas = {prop.area for prop in rows if prop.area}
        profiles = {
            profile.area: profile
            for profile in session.execute(select(AreaProfile).where(AreaProfile.area.in_(areas))).scalars()
        } if areas else {}
        results = [_card(prop, args, profiles) for prop in rows]
        if results or not args.property_types:
            return {"count": len(results), "results": results}
        counts = dict(session.execute(
            select(Property.property_type, func.count()).where(*_filters(args, types=False))
            .group_by(Property.property_type)
        ).all())

    return {"count": 0, "results": [], **(other_types_note(counts) if counts else {})}


# --- get_area_profile --------------------------------------------------------

def get_area_profile(args: AreaArgs) -> dict:
    """Human-approved findings for places in a district, plus the district-wide ones.

    An exact read of one row: no search, no model call, nothing fetched from the web.
    """
    with session_scope() as session:
        return profile_view(get_profile(session, args.area), args.area, args.places, args.topics)


# --- get_property_details ----------------------------------------------------

def _fees(prop: Property) -> dict:
    agency_legal = None
    if prop.agency_legal_pct is not None:
        pct = Decimal(str(prop.agency_legal_pct))
        amount = Decimal(str(prop.rent)) * pct / 100 if prop.rent is not None else None
        agency_legal = f"{float(pct):g}% of rent" + (f" ({_naira(amount)})" if amount is not None else "")

    management = None
    if prop.management_fee is not None:
        management = (
            f"{float(prop.management_fee):g}% of rent"
            if prop.management_fee_is_percent
            else _naira(prop.management_fee)
        ) + " (recurring)"

    other = None
    if prop.other_fees is not None:
        other = _naira(prop.other_fees)
        if prop.other_fees_note:
            other += f" -- agent's wording: {prop.other_fees_note}"
        if prop.other_fees_recurring:
            other += " (recurring)"

    return _drop_empty({
        "rent_per_year": _naira(prop.rent),
        "caution_fee": _naira(prop.caution_fee),
        "agency_and_legal": agency_legal,
        "inspection_fee": _naira(prop.inspection_fee),
        "service_charge": f"{_naira(prop.service_charge)} (recurring)" if prop.service_charge is not None else None,
        "management_fee": management,
        "other_fees": other,
        "move_in_total": _naira(prop.total_move_in_cost),
        "agents_own_total": _naira(prop.stated_total_package),
    })


def _footage(prop: Property) -> dict:
    media = _media(prop)
    rooms = [
        _drop_empty({
            "room": (room.get("room_type") or "").replace("_", " "),
            "size": room.get("size_impression"),
            "floor": room.get("floor"),
            "ceiling": None if room.get("ceiling") == "not_seen" else room.get("ceiling"),
            "walls": room.get("walls"),
            "fittings": room.get("fittings"),
        })
        for room in media.get("rooms") or []
    ]
    return _drop_empty({
        "summary": media.get("summary"),
        "finish": media.get("finish_quality"),
        "fittings": media.get("fittings_quality"),
        "completion": media.get("completion_state"),
        "newness": media.get("newness"),
        "natural_light": media.get("natural_light"),
        "occupied_when_filmed": media.get("occupied"),
        "building": media.get("building_form"),
        "ac_units_seen": media.get("ac_units_seen"),
        "rooms": rooms,
    })


def get_property_details(args: DetailsArgs) -> dict:
    with session_scope() as session:
        prop = session.execute(select(Property).where(_ref_filter(args.ref))).scalars().first()
        if prop is None:
            raise ToolError(f"No property has the ref {args.ref}.")
        return _drop_empty({
            "ref": ref_of(prop),
            "type": _type_label(prop),
            "bedrooms": prop.bedrooms,
            "area": prop.area,
            "location": prop.location_raw,
            "fees": _fees(prop),
            "eligibility": prop.eligibility_notes,
            "agent_claims_unverified": prop.other_notes,
            "footage_shows": _footage(prop),
            "visible_concerns": footage_concerns(prop),
            "heads_up": fee_notes(prop),
            "photos": len(prop.photo_urls or []),
            "videos": len(prop.video_urls or []),
        })


# --- registry ----------------------------------------------------------------

def _tool_schema(name: str, description: str, args_model: type[BaseModel]) -> dict:
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": args_model.model_json_schema(),
        },
    }


TOOLS = {
    "search_properties": (search_properties, SearchArgs),
    "get_property_details": (get_property_details, DetailsArgs),
    "get_area_profile": (get_area_profile, AreaArgs),
}

TOOL_SCHEMAS = [
    _tool_schema(
        "search_properties",
        "Find rentals. Hard criteria filter; soft_preferences or like_ref only "
        "rank. Returns each property's ref and a short summary; the renter sees "
        "the full card for each ref you show as [[H14]].",
        SearchArgs,
    ),
    _tool_schema(
        "get_property_details",
        "Full fee breakdown, eligibility, the agent's unverified claims, and what "
        "the footage shows and visible_concerns -- those two only for when the "
        "renter asks what the home looks like. By ref.",
        DetailsArgs,
    ),
    _tool_schema(
        "get_area_profile",
        "Researched, human-approved findings (flooding, power, roads, security, "
        "network, water, demolition) for places in a district and for the district "
        "as a whole, each with its source and date, plus the district's known_places.",
        AreaArgs,
    ),
]
