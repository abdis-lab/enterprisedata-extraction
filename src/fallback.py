"""Stage 2 (reflection re-prompting) and Stage 3 (heuristic repair + DLQ) helpers.

Anti-pattern guards implemented here:

* **No context stuffing**: :func:`select_relevant_context` returns only the
  document lines related to the failing fields (keyword windows), hard-capped
  by ``max_chars``. The corrective prompt never contains the full document.
* **No silent swallowing**: :func:`heuristic_repair` only returns a *candidate
  dict*. The caller must still run full Pydantic validation on it; a repaired
  payload that fails validation goes to the DLQ, never back to the caller as a
  half-empty "success".
"""

from __future__ import annotations

import hashlib
import json
import re
import threading
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import json_repair
from pydantic import ValidationError

# --------------------------------------------------------------------------- #
# Error capture
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class FieldError:
    loc: str        # dotted path, e.g. "line_items.1.quantity" ("<root>" for model-level)
    type: str       # pydantic error type, e.g. "greater_than"
    msg: str
    input: Any      # offending value as the model emitted it (truncated)

    def as_dict(self) -> dict[str, Any]:
        return {"loc": self.loc, "type": self.type, "msg": self.msg, "input": self.input}


def _short(value: Any, limit: int = 160) -> Any:
    text = value if isinstance(value, str) else json.dumps(value, default=str)
    return text if len(text) <= limit else text[: limit - 3] + "..."


def format_validation_errors(exc: ValidationError) -> list[FieldError]:
    errors: list[FieldError] = []
    for err in exc.errors(include_url=False):
        loc = ".".join(str(p) for p in err.get("loc", ())) or "<root>"
        errors.append(FieldError(loc=loc, type=err.get("type", "unknown"),
                                 msg=err.get("msg", ""), input=_short(err.get("input"))))
    return errors


def json_decode_error(exc: Exception, raw: str) -> list[FieldError]:
    return [FieldError(loc="<json>", type="json_invalid", msg=str(exc), input=_short(raw))]


def render_error_diff(errors: list[FieldError]) -> str:
    """Human/LLM-readable diff: path, what was received, what was expected."""
    lines = []
    for e in errors:
        received = "<missing>" if e.type == "missing" else e.input
        lines.append(f"- field `{e.loc}` [{e.type}]\n"
                     f"    received: {received}\n"
                     f"    expected: {e.msg}")
    return "\n".join(lines)


# --------------------------------------------------------------------------- #
# Targeted context selection (token-budget aware)
# --------------------------------------------------------------------------- #

# Field name -> document keywords likely to sit near that value.
_FIELD_KEYWORDS: dict[str, tuple[str, ...]] = {
    "invoice_number": ("invoice", "inv", "no.", "number", "#"),
    "invoice_date": ("date", "issued", "invoice date"),
    "due_date": ("due", "payable", "terms"),
    "currency": ("currency", "$", "€", "£", "usd", "eur", "gbp", "total"),
    "purchase_order": ("po", "purchase order"),
    "vendor": ("from", "vendor", "seller", "remit", "supplier"),
    "bill_to": ("bill to", "billed to", "customer", "sold to"),
    "tax_id": ("vat", "ein", "tax id", "gst", "tin"),
    "address": ("street", "suite", "ave", "road", "st.", "city"),
    "country": ("usa", "united states", "germany", "uk", "country"),
    "line_items": ("qty", "quantity", "unit", "amount", "description", "sku", "item"),
    "quantity": ("qty", "quantity"),
    "unit_price": ("unit", "price", "rate"),
    "line_total": ("amount", "line total"),
    "subtotal": ("subtotal", "sub-total", "sub total"),
    "discount_total": ("discount", "rebate", "credit"),
    "tax_rate_percent": ("tax", "vat", "%"),
    "tax_amount": ("tax", "vat", "gst"),
    "shipping": ("shipping", "freight", "delivery", "handling"),
    "total_amount": ("total", "amount due", "balance due", "grand total"),
    "<root>": ("subtotal", "total", "tax", "discount", "shipping", "due", "amount due"),
}


def _keywords_for(error: FieldError) -> set[str]:
    words: set[str] = set()
    for part in error.loc.split("."):
        words.update(_FIELD_KEYWORDS.get(part, ()))
    if error.loc == "<json>":
        words.update(_FIELD_KEYWORDS["<root>"])
    if error.type.startswith("value_error") or error.loc == "<root>":
        # Model-level reconciliation errors mention field names in the message.
        for field, kws in _FIELD_KEYWORDS.items():
            if field in error.msg:
                words.update(kws)
    # The offending value itself is a strong anchor ("12th of Oct" etc.).
    if isinstance(error.input, str) and 2 < len(error.input) < 60 and error.input[0] not in "{[":
        words.add(error.input.lower())
    return {w for w in words if w}


def select_relevant_context(document: str, errors: list[FieldError], *,
                            max_chars: int = 1800, window: int = 1) -> str:
    """Return only the document lines relevant to ``errors`` (± ``window``
    neighbouring lines), in original order, capped at ``max_chars``."""
    lines = [ln for ln in document.splitlines()]
    if not lines:
        return ""
    keywords: set[str] = set()
    for e in errors:
        keywords |= _keywords_for(e)

    hits: list[int] = []
    for i, line in enumerate(lines):
        low = line.lower()
        if any(_kw_match(kw, low) for kw in keywords):
            hits.append(i)

    keep: set[int] = set()
    for i in hits:
        keep.update(range(max(0, i - window), min(len(lines), i + window + 1)))

    out: list[str] = []
    used = 0
    last = -2
    for i in sorted(keep):
        line = lines[i].strip()
        if not line:
            continue
        if i != last + 1 and out:
            out.append("...")
        if used + len(line) + 1 > max_chars:
            out.append("...[context truncated to fit token budget]")
            break
        out.append(line)
        used += len(line) + 1
        last = i
    return "\n".join(out)


def _kw_match(kw: str, line: str) -> bool:
    if len(kw) <= 3 and kw.isalpha():
        return re.search(rf"\b{re.escape(kw)}\b", line) is not None
    return kw in line


# --------------------------------------------------------------------------- #
# Corrective prompt
# --------------------------------------------------------------------------- #

REFLECTION_SYSTEM_PROMPT = (
    "You are a meticulous data-correction agent. You previously extracted an invoice "
    "into JSON but it FAILED strict schema validation. Return the COMPLETE corrected "
    "JSON object (not a patch) that conforms to the schema. Fix ONLY what the "
    "validation errors require, using the document excerpts as ground truth. "
    "Never invent values that are not supported by the excerpts: if a required value "
    "truly does not exist, keep the field but use the closest value printed in the "
    "document. Dates must be ISO-8601 (YYYY-MM-DD). Money must be plain numbers "
    "without symbols or thousands separators. Currency must be an ISO-4217 code."
)


def build_reflection_messages(*, previous_output: str, errors: list[FieldError],
                              context_excerpt: str, attempt: int,
                              max_previous_chars: int = 6000) -> list[dict[str, str]]:
    prev = previous_output if len(previous_output) <= max_previous_chars else (
        previous_output[:max_previous_chars] + "\n...[truncated]")
    user = (
        f"Correction attempt #{attempt}.\n\n"
        f"## Validation errors (exact diff)\n{render_error_diff(errors)}\n\n"
        f"## Your previous JSON output\n```json\n{prev}\n```\n\n"
        f"## Relevant document excerpts (only the parts related to the failing fields)\n"
        f"```text\n{context_excerpt or '(no matching lines found)'}\n```\n\n"
        "Return the full corrected JSON object only."
    )
    return [{"role": "system", "content": REFLECTION_SYSTEM_PROMPT},
            {"role": "user", "content": user}]


def estimate_tokens(text_or_messages: str | list[dict[str, str]]) -> int:
    """Cheap ~4-chars-per-token estimate, good enough for audit comparisons."""
    if isinstance(text_or_messages, list):
        text_or_messages = "".join(m["content"] for m in text_or_messages)
    return max(1, len(text_or_messages) // 4)


# --------------------------------------------------------------------------- #
# Stage 3: heuristic repair
# --------------------------------------------------------------------------- #

def heuristic_repair(raw: str) -> dict[str, Any] | None:
    """Repair syntactically broken JSON (markdown fences, trailing commas,
    single quotes, truncated braces). Returns ``None`` when nothing object-like
    can be recovered. The result is a CANDIDATE: it must be re-validated."""
    if not raw or not raw.strip():
        return None
    try:
        repaired = json_repair.loads(raw)
    except Exception:  # json_repair is best-effort; never crash the worker
        return None
    if isinstance(repaired, list) and len(repaired) == 1 and isinstance(repaired[0], dict):
        repaired = repaired[0]
    if not isinstance(repaired, dict) or not repaired:
        return None
    return repaired


# --------------------------------------------------------------------------- #
# Dead-letter queue
# --------------------------------------------------------------------------- #

class DeadLetterQueue:
    """Append-only JSONL DLQ on disk for human review. Thread-safe."""

    def __init__(self, path: str | Path = "dlq/dead_letters.jsonl") -> None:
        self.path = Path(path)
        self._lock = threading.Lock()

    def push(self, *, document: str, source_name: str, raw_payloads: list[str],
             errors: list[dict[str, Any]], audit_log: list[dict[str, Any]],
             reason: str) -> dict[str, Any]:
        entry = {
            "dlq_id": hashlib.sha256(
                f"{source_name}{datetime.now(timezone.utc).isoformat()}{document[:200]}".encode()
            ).hexdigest()[:16],
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "source_name": source_name,
            "document_sha256": hashlib.sha256(document.encode()).hexdigest(),
            "document_preview": document[:500],
            "reason": reason,
            "failed_payloads": raw_payloads,
            "final_errors": errors,
            "audit_log": audit_log,
            "status": "PENDING_HUMAN_REVIEW",
        }
        with self._lock:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(entry, default=str) + "\n")
        return entry

    def read_all(self) -> list[dict[str, Any]]:
        if not self.path.exists():
            return []
        out = []
        for line in self.path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                try:
                    out.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
        return out
