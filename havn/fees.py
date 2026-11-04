"""Pipeline step 6: derive `total_move_in_cost` in Python, not in the model.

The model hands us numbers (havn/extract.py); this module does the arithmetic:

    rent + caution_fee + agency_legal_pct% of rent + inspection_fee + one-off
    other fees

Recurring charges are left out: service charge and management fee are ongoing,
not payable-once-to-move-in. Fees named without an amount ("ESC TBD") are left
out too, and both exclusions are *written down* rather than guessed at.

That means our number can sit below an agent's own "TOTAL PACKAGE", which
usually folds the first year's service charge in. `cross_check_stated_total`
catches exactly that and turns it into a confidence note for the human at
review -- a disagreement is a flag, not a crash.
"""
from __future__ import annotations

from decimal import Decimal

if not __package__:
    # Run as a plain file (python havn/fees.py): put the project root on the path so
    # the `havn` package imports below resolve.
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from havn.extract import Extraction

# Agents round. A gap smaller than this is not worth a human's attention.
_TOTAL_TOLERANCE = Decimal("1000")

# Human-readable names for the confidence notes.
_FEE_LABELS = {
    "caution_fee": "Caution fee",
    "agency_legal_pct": "Agency/legal percentage",
    "service_charge": "Service charge",
    "management_fee": "Management fee",
    "inspection_fee": "Inspection fee",
    "other_fees": "Other fees",
}


def _money(value: float | None) -> Decimal | None:
    return None if value is None else Decimal(str(value))


def compute_total_move_in_cost(extraction: Extraction) -> tuple[Decimal | None, list[str]]:
    """Return (total, exclusion_notes).

    Returns (None, notes) when rent itself is unknown -- a move-in total with no
    rent in it would be actively misleading.
    """
    notes: list[str] = []
    rent = _money(extraction.rent)
    if rent is None:
        return None, ["total_move_in_cost not computed: rent is missing or unstated."]

    total = rent
    for amount in (_money(extraction.caution_fee), _money(extraction.inspection_fee)):
        if amount is not None:
            total += amount

    pct = _money(extraction.agency_legal_pct)
    if pct is not None:
        total += rent * pct / Decimal(100)

    if extraction.other_fees is not None:
        label = extraction.other_fees_note or "other fees"
        if extraction.other_fees_recurring:
            notes.append(f"{label} is recurring and is excluded from the move-in total.")
        else:
            total += _money(extraction.other_fees)

    if extraction.service_charge is not None:
        notes.append(
            f"Service charge of {_money(extraction.service_charge):,.0f} is recurring and "
            "is excluded from the move-in total."
        )
    if extraction.management_fee is not None:
        stated = (
            f"{extraction.management_fee:g}% of rent"
            if extraction.management_fee_is_percent
            else f"{_money(extraction.management_fee):,.0f}"
        )
        notes.append(
            f"Management fee of {stated} is recurring and is excluded from the "
            "move-in total."
        )

    for fee in extraction.unstated_fees:
        notes.append(
            f"{_FEE_LABELS.get(fee, fee)} applies but no amount was stated; "
            "excluded from the move-in total."
        )

    return total.quantize(Decimal(1)), notes


def cross_check_stated_total(computed: Decimal | None, extraction: Extraction) -> str | None:
    """Compare our arithmetic against a total the agent stated themselves.

    A mismatch usually means the agent folded in a fee we deliberately exclude,
    but it can also mean their own arithmetic is wrong -- worth knowing before a
    renter budgets against it either way.
    """
    stated = _money(extraction.stated_total_package)
    if stated is None or computed is None:
        return None

    delta = stated - computed
    if abs(delta) <= _TOTAL_TOLERANCE:
        return None

    service_charge = _money(extraction.service_charge)
    hint = ""
    if service_charge is not None and abs(delta - service_charge) <= _TOTAL_TOLERANCE:
        hint = (
            " -- the difference is exactly the service charge, which we exclude "
            "as recurring"
        )
    return (
        f"Agent states a total of {stated:,.0f}, which is {abs(delta):,.0f} "
        f"{'above' if delta > 0 else 'below'} our computed move-in total of "
        f"{computed:,.0f}{hint}."
    )
