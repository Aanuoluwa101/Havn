"""Pipeline step 4: geocode once, cache forever.

Nominatim first -- free, and it handles the district-level part of these
addresses fine. Google is the escalation path only, because Nigerian addresses
here are largely informal and landmark-based ("Trademoore Estate phase 3",
"peace village Catholic Church") and Google retired its flat $200/month credit
in March 2025, so every call is now billable.

Nothing in this module runs at chat time.
"""
from __future__ import annotations

import time
from dataclasses import dataclass

import httpx

if not __package__:
    # Run as a plain file (python havn/geocode.py): put the project root on the path so
    # the `havn` package imports below resolve.
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from havn.config import NOMINATIM_URL, NOMINATIM_USER_AGENT, load_settings

# Nominatim's usage policy caps anonymous use at 1 request/second.
_MIN_INTERVAL_SECONDS = 1.1
_last_request_at = 0.0

GOOGLE_GEOCODING_URL = "https://maps.googleapis.com/maps/api/geocode/json"

# Everything we geocode is in the FCT; without this, "Garki" and "Kubwa" match
# places in other states and other countries entirely.
_ABUJA_VIEWBOX = "6.90,9.30,7.70,8.80"  # left,top,right,bottom


@dataclass
class GeocodeResult:
    lat: float | None
    lng: float | None
    provider: str
    confidence: str          # "high" | "low" | "none"
    matched_name: str | None
    note: str | None = None


def _throttle() -> None:
    global _last_request_at
    elapsed = time.time() - _last_request_at
    if elapsed < _MIN_INTERVAL_SECONDS:
        time.sleep(_MIN_INTERVAL_SECONDS - elapsed)
    _last_request_at = time.time()


def _nominatim(query: str) -> GeocodeResult:
    _throttle()
    response = httpx.get(
        NOMINATIM_URL,
        params={
            "q": query,
            "format": "jsonv2",
            "limit": 1,
            "countrycodes": "ng",
            "viewbox": _ABUJA_VIEWBOX,
            "bounded": 1,
        },
        headers={"User-Agent": NOMINATIM_USER_AGENT},
        timeout=20.0,
    )
    response.raise_for_status()
    results = response.json()
    if not results:
        return GeocodeResult(None, None, "nominatim", "none", None)

    hit = results[0]
    # importance is Nominatim's own relevance score; a low one on an informal
    # address usually means it matched the district and ignored the landmark.
    importance = float(hit.get("importance") or 0)
    confidence = "high" if importance >= 0.25 else "low"
    return GeocodeResult(
        lat=float(hit["lat"]),
        lng=float(hit["lon"]),
        provider="nominatim",
        confidence=confidence,
        matched_name=hit.get("display_name"),
    )


def _google(query: str, api_key: str) -> GeocodeResult:
    response = httpx.get(
        GOOGLE_GEOCODING_URL,
        params={"address": query, "key": api_key, "region": "ng",
                "components": "country:NG|administrative_area:FCT"},
        timeout=20.0,
    )
    response.raise_for_status()
    payload = response.json()
    if payload.get("status") != "OK" or not payload.get("results"):
        return GeocodeResult(None, None, "google", "none", None,
                             note=f"Google geocoding returned {payload.get('status')}.")

    hit = payload["results"][0]
    location = hit["geometry"]["location"]
    location_type = hit["geometry"].get("location_type", "")
    return GeocodeResult(
        lat=float(location["lat"]),
        lng=float(location["lng"]),
        provider="google",
        confidence="high" if location_type in {"ROOFTOP", "RANGE_INTERPOLATED"} else "low",
        matched_name=hit.get("formatted_address"),
    )


def geocode(location_raw: str | None, area: str | None) -> GeocodeResult:
    """Resolve a listing's location to coordinates.

    Tries the full informal address first, then falls back to the canonical
    district alone -- district-level coordinates are genuinely useful for a
    commute estimate, and are honestly labelled as low confidence rather than
    passed off as the building's location.
    """
    candidates = [c for c in (location_raw, area) if c]
    if not candidates:
        return GeocodeResult(None, None, "none", "none", None,
                             note="No location text to geocode.")

    settings = load_settings()
    last: GeocodeResult | None = None

    for index, candidate in enumerate(candidates):
        query = candidate if "abuja" in candidate.lower() else f"{candidate}, Abuja, Nigeria"
        result = _nominatim(query)
        if result.confidence == "high":
            if index > 0:
                result.confidence = "low"
                result.note = (
                    f"Could not resolve '{location_raw}'; coordinates are for the "
                    f"{candidate} district, not the specific address."
                )
            return result
        last = result

    # Escalate only for the genuinely unresolved, and only if a key exists.
    if settings.google_geocoding_api_key:
        query = candidates[0]
        result = _google(
            query if "abuja" in query.lower() else f"{query}, Abuja, Nigeria",
            settings.google_geocoding_api_key,
        )
        if result.lat is not None:
            return result
        last = result

    if last and last.lat is not None:
        last.note = (
            f"Low-confidence geocode for '{candidates[0]}'"
            + ("." if settings.google_geocoding_api_key else
               "; no GOOGLE_GEOCODING_API_KEY set, so no escalation was attempted.")
        )
        return last

    return GeocodeResult(
        None, None, "nominatim", "none", None,
        note=f"Could not geocode '{candidates[0]}'"
             + ("." if settings.google_geocoding_api_key else
                "; no GOOGLE_GEOCODING_API_KEY set, so no escalation was attempted."),
    )
