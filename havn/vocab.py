"""Controlled vocabularies.

`area` and `property_type` are both used as exact-match SQL filters in
`search_properties`, so free text here means silently-empty result sets
("Lugbe" vs "lugbe" vs "Lugbe FHA"). Everything written to those two columns
must come from these tuples.

These are handed to the extraction model as Literal types, so the model can
only answer with a member of the list -- which is why there is no alias or fuzzy
resolver in code here any more. The wordings below are guidance the model reads,
not a lookup we run. Mapping "trade more estate phase 3" or "peace
village Catholic Church" onto Lugbe is exactly the open-ended variance a
hand-maintained regex map could never finish enumerating, and the model does it
without being told the estates' names.
"""
from __future__ import annotations

AREAS: tuple[str, ...] = (
    "Asokoro",
    "Central Area",
    "Garki",
    "Guzape",
    "Maitama",
    "Wuse",
    "Apo Dutse",
    "Dakibiyu",
    "Duboyi",
    "Durumi",
    "Gaduwa",
    "Games Village, Kaura",
    "Gudu",
    "Jabi",
    "Jahi",
    "Kado",
    "Katampe",
    "Kukwaba",
    "Mabushi",
    "Utako",
    "Wuye",
    "Galadimawa",
    "Gwarinpa",
    "Kabusa",
    "Karmo",
    "Life Camp",
    "Lokogoma",
    "Nbora",
    "Idu",
    "Karsana",
    "Dawaki",
    "Kubwa",
    "Kuje",
    "Lugbe",
    "Mpape",
    "Piwoyi"
)

# The kinds of home, each with the wordings that mean it. Both the extraction
# prompt and the search tool are given this same mapping, so ingestion and search
# land on the same word. The earlier list of 18 overlapping types did not: a
# one-bedroom flat was stored as `mini_flat`, the agent searched `flat_apartment`
# with bedrooms=1, and matching homes silently vanished.
#
# Size is never a type: "3 bedroom flat" is `flat` with bedrooms=3. Wordings that
# do imply a size say so. To teach it a new word an agent or a renter uses, add it
# here; nothing else needs to change.
PROPERTY_TYPE_WORDINGS: dict[str, tuple[str, ...]] = {
    "self_contain": (
        "self con", "selfcon", "sefcon", "one room", "room self contain",
        "single room self contained", "studio", "studio apartment", "bedsitter",
    ),
    "flat": (
        "apartment", "2 or 3 bedroom flat", "penthouse", "one bedroom flat",
        "mini flat (1 bedroom)", "miniflat (1 bedroom)",
        "room and parlour self contain (1 bedroom)", "R&P S/C (1 bedroom)",
        "room and parlour, facilities not stated (1 bedroom)",
    ),
    "boys_quarters": ("BQ", "DSQ", "staff quarters", "servant quarters", "self contain BQ"),
    "shared": (
        "face-me-I-face-you", "single room with shared toilet or bathroom",
        "room and parlour with shared toilet or bathroom", "tenement",
    ),
    "bungalow": ("detached bungalow", "semi-detached bungalow", "terraced bungalow"),
    "duplex": (
        "detached duplex", "semi-detached duplex", "terrace duplex", "maisonette",
        "wing of a duplex",
    ),
    "other": ("mansion", "whole block of flats", "anything that fits none of these"),
}

PROPERTY_TYPES: tuple[str, ...] = tuple(PROPERTY_TYPE_WORDINGS)

# A BQ says where a unit is, not its layout, and is usually what a renter means by
# a self-contain, so that search also includes them. One way only: someone asking
# for a BQ wants a BQ. Lives in code because the agent forgetting would silently
# hide matching homes. A BQ is always stored as `boys_quarters`.
ALSO_MATCHES: dict[str, tuple[str, ...]] = {"self_contain": ("boys_quarters",)}


def matching_types(types: list[str]) -> list[str]:
    """Every stored type a search for these types should match."""
    matched = list(types)
    for kind in types:
        matched += [also for also in ALSO_MATCHES.get(kind, ()) if also not in matched]
    return matched


def property_type_guide() -> str:
    """The mapping as text, for the extraction prompt and the search tool."""
    return "\n".join(
        f"- {kind}: {', '.join(wordings)}" for kind, wordings in PROPERTY_TYPE_WORDINGS.items()
    )
