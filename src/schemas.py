"""Strictly typed Pydantic v2 domain models for invoice extraction.

Design rules (enforced on purpose, see ai_prompt_log.md audit):

* Pydantic **v2 only**: ``field_validator`` / ``model_validator`` /
  ``model_dump`` / ``model_validate``. No ``@validator``, ``.dict()``,
  ``.parse_obj()`` or ``class Config``.
* Messy real-world values ("$1,249.50", "12th of Oct, 2024", "8.25%", "€")
  are normalised by *custom pre-parsers* that run in ``mode="before"`` so
  Pydantic's strict type validation only ever sees clean values. Anything the
  pre-parser cannot understand is passed through unchanged so that Pydantic
  raises a precise, field-addressed ``ValidationError`` (which feeds the
  reflection loop) instead of a silent ``None``.
* Money uses ``Decimal`` (never float) and is quantised to 2 places.
"""

from __future__ import annotations

import re
from datetime import date, datetime
from decimal import ROUND_HALF_UP, Decimal, InvalidOperation
from enum import StrEnum
from typing import Annotated, Any

from pydantic import (
    AfterValidator,
    BaseModel,
    BeforeValidator,
    ConfigDict,
    Field,
    field_validator,
    model_validator,
)

RECONCILIATION_TOLERANCE = Decimal("0.02")
TWO_PLACES = Decimal("0.01")

# --------------------------------------------------------------------------- #
# Pre-parsers (pure functions, unit tested independently)
# --------------------------------------------------------------------------- #

_MONTHS = {
    "jan": 1, "january": 1, "feb": 2, "february": 2, "mar": 3, "march": 3,
    "apr": 4, "april": 4, "may": 5, "jun": 6, "june": 6, "jul": 7, "july": 7,
    "aug": 8, "august": 8, "sep": 9, "sept": 9, "september": 9, "oct": 10,
    "october": 10, "nov": 11, "november": 11, "dec": 12, "december": 12,
}
_MONTH_RE = "|".join(sorted(_MONTHS, key=len, reverse=True))


def parse_flexible_date(value: Any, *, day_first: bool = False) -> Any:
    """Normalise non-standard date strings to ``datetime.date``.

    Handles ISO-8601, "12th of Oct, 2024", "Oct 12 2024", "October 12th, 2024",
    "12-Oct-2024", "2024/10/12", "10/12/2024" (US month-first by default; if the
    first number is > 12 it is unambiguously day-first).

    Returns the input unchanged when it cannot be parsed so that Pydantic
    reports a typed ``date_from_datetime_parsing`` error for that exact field.
    """
    if value is None or isinstance(value, date):
        return value.date() if isinstance(value, datetime) else value
    if not isinstance(value, str):
        return value

    raw = value.strip()
    if not raw:
        return value

    # ISO date or ISO datetime ("2024-10-12" / "2024-10-12T00:00:00Z")
    iso = re.fullmatch(r"(\d{4})-(\d{1,2})-(\d{1,2})(?:[T ].*)?", raw)
    if iso:
        return _safe_date(int(iso[1]), int(iso[2]), int(iso[3]), value)

    s = raw.lower()
    s = re.sub(r"(\d+)(st|nd|rd|th)\b", r"\1", s)  # 12th -> 12
    s = re.sub(r"\bof\b", " ", s)
    s = re.sub(r"[,.]", " ", s)
    s = re.sub(r"\s+", " ", s).strip()

    # 12 oct 2024  /  12-oct-2024
    m = re.fullmatch(rf"(\d{{1,2}})[ \-/]({_MONTH_RE})[ \-/](\d{{4}})", s)
    if m:
        return _safe_date(int(m[3]), _MONTHS[m[2]], int(m[1]), value)

    # oct 12 2024  /  october-12-2024
    m = re.fullmatch(rf"({_MONTH_RE})[ \-/](\d{{1,2}})[ \-/](\d{{4}})", s)
    if m:
        return _safe_date(int(m[3]), _MONTHS[m[1]], int(m[2]), value)

    # 2024/10/12
    m = re.fullmatch(r"(\d{4})[/.](\d{1,2})[/.](\d{1,2})", raw)
    if m:
        return _safe_date(int(m[1]), int(m[2]), int(m[3]), value)

    # 10/12/2024 or 12.10.2024
    m = re.fullmatch(r"(\d{1,2})[/.\-](\d{1,2})[/.\-](\d{4})", raw)
    if m:
        a, b, year = int(m[1]), int(m[2]), int(m[3])
        if a > 12 or day_first:
            day, month = a, b
        else:
            month, day = a, b
        return _safe_date(year, month, day, value)

    return value


def _safe_date(year: int, month: int, day: int, original: Any) -> Any:
    try:
        return date(year, month, day)
    except ValueError:
        return original  # e.g. 31/31/2024 -> let Pydantic raise a typed error


_CURRENCY_NOISE = re.compile(r"[A-Za-z$€£¥₹\s]")


def parse_money(value: Any) -> Any:
    """Normalise "$1,249.50", "USD 1 249,50", "(120.00)", "1.249,50 €" -> Decimal.

    Unparseable input is returned unchanged so Pydantic raises a field-level
    ``decimal_parsing`` error rather than silently coercing to 0 / None.
    """
    if value is None or isinstance(value, bool):
        return value
    if isinstance(value, Decimal):
        return value.quantize(TWO_PLACES, rounding=ROUND_HALF_UP)
    if isinstance(value, (int, float)):
        return Decimal(str(value)).quantize(TWO_PLACES, rounding=ROUND_HALF_UP)
    if not isinstance(value, str):
        return value

    s = value.strip()
    if not s:
        return value
    negative = s.startswith("(") and s.endswith(")") or s.startswith("-")
    s = s.strip("()").lstrip("-").strip()
    s = _CURRENCY_NOISE.sub("", s)
    if not s:
        return value

    # Decide decimal separator: whichever of , or . appears LAST with 1-2
    # trailing digits is the decimal mark ("1.249,50" vs "1,249.50").
    if "," in s and "." in s:
        if s.rfind(",") > s.rfind("."):
            s = s.replace(".", "").replace(",", ".")
        else:
            s = s.replace(",", "")
    elif "," in s:
        head, _, tail = s.rpartition(",")
        s = f"{head.replace(',', '')}.{tail}" if len(tail) in (1, 2) else s.replace(",", "")

    try:
        amount = Decimal(s)
    except InvalidOperation:
        return value
    if negative:
        amount = -amount
    return amount.quantize(TWO_PLACES, rounding=ROUND_HALF_UP)


def parse_percent(value: Any) -> Any:
    """"8.25%" / "8,25 %" / 0.0825 (fraction) -> Decimal("8.25")."""
    if value is None or isinstance(value, bool):
        return value
    if isinstance(value, str):
        s = value.strip().rstrip("%").strip().replace(",", ".")
        try:
            return Decimal(s).quantize(Decimal("0.001"))
        except InvalidOperation:
            return value
    if isinstance(value, (int, float, Decimal)):
        d = Decimal(str(value))
        # A bare fraction like 0.0825 almost certainly means 8.25 %.
        if Decimal(0) < d < Decimal(1) and d.as_tuple().exponent < -2:
            d = d * 100
        return d.quantize(Decimal("0.001"))
    return value


class CurrencyCode(StrEnum):
    USD = "USD"
    EUR = "EUR"
    GBP = "GBP"
    CAD = "CAD"
    AUD = "AUD"
    JPY = "JPY"
    INR = "INR"
    CHF = "CHF"


_CURRENCY_ALIASES = {
    "$": "USD", "us$": "USD", "usd": "USD", "us dollar": "USD", "us dollars": "USD",
    "dollars": "USD", "€": "EUR", "eur": "EUR", "euro": "EUR", "euros": "EUR",
    "£": "GBP", "gbp": "GBP", "pound sterling": "GBP", "pounds": "GBP",
    "c$": "CAD", "cad": "CAD", "a$": "AUD", "aud": "AUD", "¥": "JPY",
    "jpy": "JPY", "yen": "JPY", "₹": "INR", "inr": "INR", "rupees": "INR",
    "chf": "CHF", "swiss francs": "CHF",
}


def parse_currency(value: Any) -> Any:
    if isinstance(value, str):
        key = value.strip().lower()
        return _CURRENCY_ALIASES.get(key, value.strip().upper())
    return value


def _strip_or_none(value: Any) -> Any:
    if isinstance(value, str):
        value = re.sub(r"\s+", " ", value).strip()
        return value or None
    return value


# --------------------------------------------------------------------------- #
# Reusable annotated types
# --------------------------------------------------------------------------- #

Money = Annotated[Decimal, BeforeValidator(parse_money)]
NonNegativeMoney = Annotated[Decimal, BeforeValidator(parse_money), Field(ge=0)]
PositiveMoney = Annotated[Decimal, BeforeValidator(parse_money), Field(gt=0)]
FlexDate = Annotated[date, BeforeValidator(parse_flexible_date)]
CleanStr = Annotated[str, BeforeValidator(_strip_or_none)]


def _check_iso_country(v: str) -> str:
    if not re.fullmatch(r"[A-Z]{2}", v):
        raise ValueError("country must be an ISO-3166 alpha-2 code, e.g. 'US'")
    return v


# --------------------------------------------------------------------------- #
# Domain models
# --------------------------------------------------------------------------- #

class _Strict(BaseModel):
    # extra="forbid" -> hallucinated keys are a validation error, not ignored.
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)


class Address(_Strict):
    street: CleanStr = Field(min_length=1, description="Street lines joined by ', '")
    city: CleanStr = Field(min_length=1)
    region: CleanStr | None = Field(default=None, description="State / province")
    postal_code: CleanStr | None = None
    country: Annotated[str, BeforeValidator(lambda v: v.strip().upper() if isinstance(v, str) else v),
                       AfterValidator(_check_iso_country)] = Field(
        description="ISO-3166 alpha-2 country code, e.g. US, DE, GB")


class Party(_Strict):
    name: CleanStr = Field(min_length=2)
    address: Address | None = None
    tax_id: CleanStr | None = Field(
        default=None,
        pattern=r"^[A-Z0-9][A-Z0-9\- ]{4,19}$",
        description="VAT / EIN / GST number exactly as printed (uppercase).",
    )

    @field_validator("tax_id", mode="before")
    @classmethod
    def _upper_tax_id(cls, v: Any) -> Any:
        return v.strip().upper() if isinstance(v, str) else v


class LineItem(_Strict):
    description: CleanStr = Field(min_length=1)
    sku: CleanStr | None = Field(default=None, pattern=r"^[A-Za-z0-9][A-Za-z0-9\-_.]{1,31}$")
    quantity: Annotated[Decimal, BeforeValidator(parse_money)] = Field(
        gt=0, description="Units billed; must be strictly positive")
    unit_price: NonNegativeMoney
    line_total: NonNegativeMoney = Field(description="quantity * unit_price as printed")

    @model_validator(mode="after")
    def _line_math(self) -> "LineItem":
        expected = (self.quantity * self.unit_price).quantize(TWO_PLACES, rounding=ROUND_HALF_UP)
        if abs(expected - self.line_total) > RECONCILIATION_TOLERANCE:
            raise ValueError(
                f"line_total {self.line_total} != quantity {self.quantity} x "
                f"unit_price {self.unit_price} = {expected}"
            )
        return self


class InvoiceRecord(_Strict):
    """A fully reconciled invoice ready for an ERP / accounting loader."""

    invoice_number: CleanStr = Field(
        pattern=r"^[A-Z0-9][A-Z0-9\-/_.]{2,31}$",
        description="Invoice identifier exactly as printed, uppercase, no spaces.",
    )
    invoice_date: FlexDate
    due_date: FlexDate | None = None
    currency: Annotated[CurrencyCode, BeforeValidator(parse_currency)] = Field(
        description="ISO-4217 code. Infer from symbols ($ -> USD, € -> EUR, £ -> GBP).")
    purchase_order: CleanStr | None = None
    vendor: Party
    bill_to: Party
    line_items: list[LineItem] = Field(min_length=1)
    subtotal: NonNegativeMoney = Field(description="Sum of line totals before discount/tax")
    discount_total: NonNegativeMoney = Field(
        default=Decimal("0.00"), description="Positive number; 0 if no discount is printed")
    tax_rate_percent: Annotated[Decimal, BeforeValidator(parse_percent)] | None = Field(
        default=None, ge=0, le=100, description="e.g. 8.25 for 8.25 %")
    tax_amount: NonNegativeMoney = Decimal("0.00")
    shipping: NonNegativeMoney = Decimal("0.00")
    total_amount: PositiveMoney = Field(description="Grand total / amount due")

    @field_validator("invoice_number", mode="before")
    @classmethod
    def _normalise_invoice_number(cls, v: Any) -> Any:
        if isinstance(v, str):
            # Strip a leaked label ("Invoice No.: 123", "INV# 123") but NOT an
            # identifier that merely starts with "INV-" ("inv-2024-0042").
            v = re.sub(r"^(?:invoice|inv)\.?\s*(?:no\.?|number|#|:)\s*[:#]?\s*", "", v.strip(), flags=re.I)
            return v.replace(" ", "").upper()
        return v

    @model_validator(mode="after")
    def _reconcile(self) -> "InvoiceRecord":
        problems: list[str] = []

        if self.due_date and self.due_date < self.invoice_date:
            problems.append(f"due_date {self.due_date} is before invoice_date {self.invoice_date}")

        line_sum = sum((li.line_total for li in self.line_items), Decimal("0"))
        if abs(line_sum - self.subtotal) > RECONCILIATION_TOLERANCE:
            problems.append(
                f"sum(line_items.line_total)={line_sum} does not match subtotal={self.subtotal}"
            )

        if self.tax_rate_percent is not None and self.tax_amount:
            expected_tax = ((self.subtotal - self.discount_total) * self.tax_rate_percent / 100
                            ).quantize(TWO_PLACES, rounding=ROUND_HALF_UP)
            if abs(expected_tax - self.tax_amount) > RECONCILIATION_TOLERANCE:
                problems.append(
                    f"tax_amount={self.tax_amount} != (subtotal - discount_total) x "
                    f"{self.tax_rate_percent}% = {expected_tax}"
                )

        computed_total = line_sum - self.discount_total + self.tax_amount + self.shipping
        if abs(computed_total - self.total_amount) > RECONCILIATION_TOLERANCE:
            problems.append(
                f"reconciliation failed: sum(line_items)={line_sum} - discount={self.discount_total} "
                f"+ tax={self.tax_amount} + shipping={self.shipping} = {computed_total}, "
                f"but total_amount={self.total_amount} (tolerance {RECONCILIATION_TOLERANCE})"
            )

        if problems:
            raise ValueError("; ".join(problems))
        return self


# --------------------------------------------------------------------------- #
# Reconciliation report (used by the UI badge; works on partial dicts too)
# --------------------------------------------------------------------------- #

class ReconciliationReport(BaseModel):
    line_items_sum: Decimal | None
    subtotal: Decimal | None
    discount_total: Decimal | None
    tax_amount: Decimal | None
    shipping: Decimal | None
    computed_total: Decimal | None
    total_amount: Decimal | None
    difference: Decimal | None
    matches: bool
    note: str = ""


def reconcile(payload: InvoiceRecord | dict | None) -> ReconciliationReport:
    """Best-effort reconciliation, safe to call on invalid/partial payloads."""
    if isinstance(payload, InvoiceRecord):
        payload = payload.model_dump()
    if not isinstance(payload, dict):
        return ReconciliationReport(**{k: None for k in (
            "line_items_sum", "subtotal", "discount_total", "tax_amount", "shipping",
            "computed_total", "total_amount", "difference")}, matches=False,
            note="No structured payload available")

    def money(v: Any) -> Decimal | None:
        out = parse_money(v)
        return out if isinstance(out, Decimal) else None

    items = payload.get("line_items") or []
    totals = [money(i.get("line_total")) for i in items if isinstance(i, dict)]
    line_sum = sum((t for t in totals if t is not None), Decimal("0")) if totals else None
    discount = money(payload.get("discount_total")) or Decimal("0")
    tax = money(payload.get("tax_amount")) or Decimal("0")
    shipping = money(payload.get("shipping")) or Decimal("0")
    total = money(payload.get("total_amount"))

    computed = None if line_sum is None else line_sum - discount + tax + shipping
    diff = None if computed is None or total is None else (total - computed)
    matches = diff is not None and abs(diff) <= RECONCILIATION_TOLERANCE and None not in totals
    note = "" if matches else ("Missing line totals or grand total" if diff is None
                               else f"Off by {diff}")
    return ReconciliationReport(
        line_items_sum=line_sum, subtotal=money(payload.get("subtotal")),
        discount_total=discount, tax_amount=tax, shipping=shipping,
        computed_total=computed, total_amount=total, difference=diff,
        matches=matches, note=note,
    )
