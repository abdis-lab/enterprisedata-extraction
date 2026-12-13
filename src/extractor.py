"""SchemaExtractor: constrained extraction -> reflection loop -> repair -> DLQ.

Pipeline
--------
Stage 1  Token-level constrained decoding. ``OpenAIBackend`` sends the
         ``InvoiceRecord`` JSON schema with ``response_format=json_schema,
         strict=True`` (OpenAI Structured Outputs), so the decoder cannot emit
         keys/types outside the schema. Business rules (reconciliation, date
         order, line math) cannot be expressed in a grammar, so the output is
         still validated with Pydantic.
Stage 2  Reflection loop. On ``ValidationError`` the exact error diff, the
         previous JSON and ONLY the relevant document excerpts are sent back
         in a corrective prompt; exponential backoff + jitter; bounded by
         ``max_retries``.
Stage 3  Heuristic repair (``json_repair``) on every raw payload collected,
         followed by FULL re-validation. If nothing validates, the document is
         written to the dead-letter queue and ``execution_status="DLQ_FAILED"``
         is returned with ``record=None``. Nothing is ever returned half-empty.
"""

from __future__ import annotations

import asyncio
import copy
import io
import json
import logging
import os
import random
import re
import time
from datetime import datetime, timezone
from enum import StrEnum
from pathlib import Path
from typing import Any, Callable, Protocol

from bs4 import BeautifulSoup
from pydantic import BaseModel, Field, ValidationError

from src.fallback import (
    DeadLetterQueue,
    FieldError,
    build_reflection_messages,
    estimate_tokens,
    format_validation_errors,
    heuristic_repair,
    json_decode_error,
    select_relevant_context,
)
from src.schemas import InvoiceRecord, ReconciliationReport, reconcile

logger = logging.getLogger("schema_extractor")

# --------------------------------------------------------------------------- #
# Document loading
# --------------------------------------------------------------------------- #


class DocumentLoadError(ValueError):
    pass


def pdf_to_text(data: bytes) -> str:
    from pypdf import PdfReader

    try:
        reader = PdfReader(io.BytesIO(data))
        pages = [(page.extract_text() or "") for page in reader.pages]
    except Exception as exc:  # corrupt / encrypted PDFs
        raise DocumentLoadError(f"Could not read PDF: {exc}") from exc
    text = "\n".join(pages).strip()
    if not text:
        raise DocumentLoadError(
            "PDF has no extractable text layer (image-only scan). Run OCR first "
            "(e.g. ocrmypdf) and re-upload.")
    return text


def html_to_text(html: str) -> str:
    """Flatten HTML to text while keeping table rows as ``a | b | c`` lines so
    line items stay aligned for the LLM."""
    soup = BeautifulSoup(html, "html.parser")
    for tag in soup(["script", "style", "noscript", "head"]):
        tag.decompose()
    for row in soup.find_all("tr"):
        cells = [c.get_text(" ", strip=True) for c in row.find_all(["td", "th"])]
        row.replace_with(soup.new_string("\n" + " | ".join(cells) + "\n"))
    for br in soup.find_all("br"):
        br.replace_with("\n")
    text = soup.get_text("\n")
    lines = [re.sub(r"[ \t\xa0]+", " ", ln).strip() for ln in text.splitlines()]
    # get_text("\n") puts blank lines around every inline tag; drop them so
    # multi-line addresses stay contiguous.
    return "\n".join(ln for ln in lines if ln)


def load_document(data: bytes | str, filename: str = "input.txt") -> str:
    name = filename.lower()
    if name.endswith(".pdf"):
        if isinstance(data, str):
            raise DocumentLoadError("PDF input must be bytes")
        return pdf_to_text(data)
    text = data.decode("utf-8", errors="replace") if isinstance(data, bytes) else data
    if name.endswith((".html", ".htm")) or re.search(r"<\s*(html|body|table|div)\b", text[:2000], re.I):
        return html_to_text(text)
    return text.strip()


def load_path(path: str | Path) -> str:
    p = Path(path)
    return load_document(p.read_bytes(), p.name)


# --------------------------------------------------------------------------- #
# Prompts & schema
# --------------------------------------------------------------------------- #

EXTRACTION_SYSTEM_PROMPT = (
    "You are an enterprise invoice extraction engine. Extract exactly ONE invoice "
    "from the document into JSON that conforms to the provided schema.\n"
    "Rules:\n"
    "- Copy values exactly as printed; never guess or invent line items, discounts or taxes.\n"
    "- Dates: ISO-8601 YYYY-MM-DD.\n"
    "- Money: plain numbers, no currency symbols or thousands separators (1249.50).\n"
    "- discount_total is a POSITIVE number (0 if none). tax_rate_percent like 8.25.\n"
    "- currency: ISO-4217 code inferred from symbols/words ($ -> USD, EUR/€ -> EUR, £ -> GBP).\n"
    "- country: ISO-3166 alpha-2 (United States -> US, Germany -> DE, Netherlands -> NL).\n"
    "- Optional values that are not printed must be null."
)


# Keywords OpenAI strict mode accepts besides structure (type/properties/
# required/additionalProperties/items/anyOf/enum/$ref/$defs/title/description).
# Anything else (e.g. minLength) can make the API reject the whole schema, so it
# is dropped from the GRAMMAR only; Pydantic still enforces it afterwards.
_STRICT_SUPPORTED_CONSTRAINTS = {
    "pattern", "format",                                     # strings
    "minimum", "maximum", "exclusiveMinimum", "exclusiveMaximum", "multipleOf",  # numbers
    "minItems", "maxItems",                                  # arrays
}
_STRICT_STRUCTURAL = {
    "type", "properties", "required", "additionalProperties", "items", "anyOf",
    "enum", "const", "$ref", "$defs", "title", "description",
}


def to_openai_strict_schema(model: type[BaseModel]) -> dict[str, Any]:
    """Convert a Pydantic v2 JSON schema to an OpenAI Structured-Outputs
    ``strict`` compatible schema:

    * every object closed (``additionalProperties: false``) and every property
      required (optional fields are already nullable ``anyOf [..., null]``);
    * no ``default`` keys; unsupported keywords (``minLength`` ...) dropped;
    * ``Field(ge=..)`` rendered as raw ``ge``/``gt`` mapped to ``minimum``/...;
    * Decimal ``number | string(pattern)`` unions collapsed to ``number`` (the
      string branch uses a look-ahead regex strict mode does not support);
    * a ``$ref`` with sibling keys (e.g. ``description``) is inlined, because
      strict mode rejects ``$ref`` siblings (the OpenAI SDK does the same).
    """
    schema = copy.deepcopy(model.model_json_schema())
    defs = schema.get("$defs", {})

    def resolve(ref: str) -> dict[str, Any]:
        name = ref.rsplit("/", 1)[-1]
        return copy.deepcopy(defs[name])

    def walk(node: Any) -> Any:
        if isinstance(node, list):
            return [walk(item) for item in node]
        if not isinstance(node, dict):
            return node

        if "$ref" in node and len(node) > 1:
            resolved = resolve(node.pop("$ref"))
            node = {**resolved, **node}  # local description/title win

        for src, dst in (("ge", "minimum"), ("gt", "exclusiveMinimum"),
                         ("le", "maximum"), ("lt", "exclusiveMaximum")):
            if src in node and not isinstance(node[src], dict):
                node[dst] = node.pop(src)

        any_of = node.get("anyOf")
        if isinstance(any_of, list):
            types = [b.get("type") for b in any_of if isinstance(b, dict)]
            if "number" in types and "string" in types:
                bounds = {k: v for b in any_of for k, v in b.items()
                          if k in ("minimum", "maximum", "exclusiveMinimum", "exclusiveMaximum")}
                node.pop("anyOf")
                node.update({"type": ["number", "null"] if "null" in types else "number", **bounds})

        node = {k: v for k, v in node.items()
                if k in _STRICT_STRUCTURAL or k in _STRICT_SUPPORTED_CONSTRAINTS}

        if "properties" in node:
            node["properties"] = {name: walk(sub) for name, sub in node["properties"].items()}
            node["additionalProperties"] = False
            node["required"] = list(node["properties"].keys())
        if "$defs" in node:
            node["$defs"] = {name: walk(sub) for name, sub in node["$defs"].items()}
        for key in ("items", "anyOf"):
            if key in node:
                node[key] = walk(node[key])
        return node

    return walk(schema)


def build_initial_messages(document: str, max_document_chars: int) -> list[dict[str, str]]:
    doc = document
    if len(doc) > max_document_chars:
        # Keep head (header, parties, items) and tail (totals): totals live at the end.
        head = int(max_document_chars * 0.7)
        tail = max_document_chars - head
        doc = doc[:head] + "\n...[middle of document truncated]...\n" + doc[-tail:]
    return [
        {"role": "system", "content": EXTRACTION_SYSTEM_PROMPT},
        {"role": "user", "content": f"Extract the invoice from this document.\n<document>\n{doc}\n</document>"},
    ]


# --------------------------------------------------------------------------- #
# LLM backends
# --------------------------------------------------------------------------- #


class LLMBackend(Protocol):
    name: str

    def generate(self, messages: list[dict[str, str]], *, phase: str) -> str:
        """Return the raw model output (expected to be a JSON string).
        ``phase`` is ``"extract"`` or ``"reflect"``."""
        ...


class LLMRefusalError(RuntimeError):
    pass


class OpenAIBackend:
    """Stage 1 constrained decoding via OpenAI Structured Outputs (strict)."""

    @property
    def name(self) -> str:
        # Shown in results/UI so a degraded (non-constrained) run is visible.
        return f"openai:{self.model} [{self.mode}]"

    def __init__(self, model: str | None = None, api_key: str | None = None,
                 base_url: str | None = None, timeout: float = 60.0) -> None:
        from openai import OpenAI

        self.model = model or os.getenv("OPENAI_MODEL", "gpt-4o-mini")
        self.client = OpenAI(api_key=api_key or os.getenv("OPENAI_API_KEY"),
                             base_url=base_url or os.getenv("OPENAI_BASE_URL") or None,
                             timeout=timeout, max_retries=2)
        self.schema = to_openai_strict_schema(InvoiceRecord)
        self.mode = "json_schema_strict"

    def _call(self, messages: list[dict[str, str]], response_format: dict[str, Any]):
        return self.client.chat.completions.create(
            model=self.model, messages=messages, temperature=0,
            response_format=response_format,
        )

    def generate(self, messages: list[dict[str, str]], *, phase: str) -> str:
        import openai

        if self.mode == "json_schema_strict":
            try:
                resp = self._call(messages, {"type": "json_schema", "json_schema": {
                    "name": "InvoiceRecord", "schema": self.schema, "strict": True}})
            except openai.BadRequestError as exc:
                if "schema" not in str(exc).lower():
                    raise
                # Model/endpoint without strict schema support: degrade to JSON
                # mode and say so in the logs (still validated downstream).
                logger.warning("Strict json_schema rejected (%s); falling back to json_object", exc)
                self.mode = "json_object"
                return self.generate(messages, phase=phase)
        else:
            schema_hint = {"role": "system", "content":
                           "Respond with JSON matching this schema:\n" + json.dumps(self.schema)}
            resp = self._call([messages[0], schema_hint, *messages[1:]], {"type": "json_object"})

        choice = resp.choices[0]
        refusal = getattr(choice.message, "refusal", None)
        if refusal:
            raise LLMRefusalError(refusal)
        return choice.message.content or ""


class ScriptedBackend:
    """Deterministic backend replaying canned responses (tests, chaos demo).
    Items may be strings or exceptions (raised to simulate API failures)."""

    name = "scripted"

    def __init__(self, responses: list[str | Exception]) -> None:
        if not responses:
            raise ValueError("ScriptedBackend needs at least one response")
        self.responses = list(responses)
        self.calls: list[dict[str, Any]] = []

    def generate(self, messages: list[dict[str, str]], *, phase: str) -> str:
        idx = min(len(self.calls), len(self.responses) - 1)
        self.calls.append({"phase": phase, "messages": messages})
        item = self.responses[idx]
        if isinstance(item, Exception):
            raise item
        return item


CHAOS_RESPONSES = [
    "Sorry!! the scan is unreadable ~~ {{ total: ???, items: [[ smudged",
    "INVOICE?? <<binary garbage>> \x00\x01 qty=-∞",
    "null",
    "[]",
]


class HeuristicBackend:
    """Offline, rule-based stand-in for an LLM so the demo and tests run
    without an API key. It emits *raw, messy* strings ("$1,249.50",
    "12th of Oct, 2024") on purpose, so the schema pre-parsers do real work.

    ``inject_fault=True`` corrupts the first extraction (drops ``currency`` and
    emits an impossible date) to demonstrate the reflection loop; on a
    ``reflect`` call it returns the uncorrupted extraction. This simulates an
    LLM correcting itself; it is not a general-purpose parser.
    """

    name = "offline-heuristic"

    def __init__(self, inject_fault: bool = False) -> None:
        self.inject_fault = inject_fault
        self._last_clean: dict[str, Any] | None = None

    def generate(self, messages: list[dict[str, str]], *, phase: str) -> str:
        if phase == "reflect" and self._last_clean is not None:
            return json.dumps(self._last_clean)
        content = messages[-1]["content"]
        m = re.search(r"<document>\n(.*)\n</document>", content, re.S)
        document = m.group(1) if m else content
        data = heuristic_parse_invoice(document)
        self._last_clean = copy.deepcopy(data)
        if self.inject_fault:
            data.pop("currency", None)
            data["invoice_date"] = "2024-13-45"
        return json.dumps(data)


# ---- rule-based parser used by HeuristicBackend ----------------------------- #

_COUNTRIES = {"united states": "US", "usa": "US", "us": "US", "germany": "DE",
              "deutschland": "DE", "netherlands": "NL", "the netherlands": "NL",
              "united kingdom": "GB", "uk": "GB", "france": "FR", "canada": "CA"}
_MONEY_TOKEN = re.compile(r"\(?-?[$€£]?\s?\d[\d.,]*\s?[€$£]?\)?")
_TAX_ID = re.compile(r"(?:vat(?:/ein)?|ein|tax\s*id|gst)[^:]*:\s*([A-Z0-9][A-Z0-9\- ]+)", re.I)


def _last_money(line: str) -> str | None:
    tokens = [t.strip() for t in _MONEY_TOKEN.findall(line) if re.search(r"\d", t)]
    tokens = [t for t in tokens if not re.fullmatch(r"\(?\d{1,2}(?:[.,]\d+)?\)?", t) or "." in t or "," in t]
    return tokens[-1] if tokens else None


def _find(pattern: str, text: str) -> str | None:
    m = re.search(pattern, text, re.I | re.M)
    return m.group(1).strip() if m else None


def _parse_party(block: list[str]) -> dict[str, Any]:
    lines = [ln.strip() for ln in block if ln.strip()]
    party: dict[str, Any] = {"name": lines[0] if lines else "", "address": None, "tax_id": None}
    rest = []
    for ln in lines[1:]:
        tid = _TAX_ID.search(ln)
        if tid:
            party["tax_id"] = tid.group(1).strip()
        else:
            rest.append(ln)
    if len(rest) >= 2:
        country = None
        if rest[-1].lower().strip(" .") in _COUNTRIES:
            country = _COUNTRIES[rest.pop().lower().strip(" .")]
        city_line = rest.pop() if len(rest) >= 2 else rest[-1]
        street = ", ".join(rest) if rest else city_line
        city, region, postal = city_line, None, None
        if m := re.fullmatch(r"(.+?),\s*([A-Z]{2})\s+(\d{5}(?:-\d{4})?)", city_line):
            city, region, postal = m.group(1), m.group(2), m.group(3)
        elif m := re.fullmatch(r"(\d{4}\s?[A-Z]{2}|\d{4,5})\s+(.+)", city_line):
            postal, city = m.group(1), m.group(2)
        party["address"] = {"street": street, "city": city, "region": region,
                            "postal_code": postal, "country": country or "US"}
    return party


def _block_after(lines: list[str], header_regex: str) -> list[str]:
    for i, ln in enumerate(lines):
        if re.match(header_regex, ln.strip(), re.I):
            inline = re.sub(header_regex, "", ln.strip(), flags=re.I).strip(" :")
            block = [inline] if inline else []
            for nxt in lines[i + 1:]:
                if (not nxt.strip() or "|" in nxt
                        or re.match(r"(invoice|sku|description|bill(ed)?\s*to|from|vendor|customer|sold\s*to|ship\s*to)\b",
                                    nxt.strip(), re.I)):
                    if block:
                        break
                    continue
                block.append(nxt)
            return block
    return []


def heuristic_parse_invoice(text: str) -> dict[str, Any]:
    lines = text.splitlines()

    vendor_block = _block_after(lines, r"^(from|vendor|supplier)\s*:?")
    if not vendor_block:  # letterhead: first non-empty lines before "INVOICE"
        for ln in lines:
            if re.match(r"\s*(tax\s+)?invoice\b", ln, re.I) and vendor_block:
                break
            if ln.strip():
                vendor_block.append(ln)
            elif vendor_block:
                break

    items = []
    for ln in lines:
        cells = [c.strip() for c in ln.split("|")]
        if len(cells) < 4:
            continue
        tail = cells[-3:]
        if not all(re.search(r"\d", c) for c in tail) or re.search(r"[a-z]{4,}", tail[0], re.I):
            continue
        item = {"description": cells[-4], "quantity": tail[0], "unit_price": tail[1], "line_total": tail[2]}
        item["sku"] = cells[-5] if len(cells) >= 5 and cells[-5] else None
        items.append(item)

    def line_with(pattern: str, exclude: str | None = None) -> str | None:
        hits = [ln for ln in lines if re.search(pattern, ln, re.I) and "|" not in ln
                and not (exclude and re.search(exclude, ln, re.I))]
        return hits[-1] if hits else None

    subtotal_line = line_with(r"sub-?\s?total")
    discount_line = line_with(r"discount|rebate")
    tax_line = line_with(r"\b(tax|vat|gst)\b", exclude=r"tax\s*id|vat\s*(no|number|id)|vat/ein|ein\b|:\s*[A-Z]{2}\d")
    ship_line = line_with(r"shipping|freight|delivery")
    total_line = line_with(r"(total due|amount due|balance due|grand total|^\s*total\b)", exclude=r"sub-?\s?total")

    currency = _find(r"currency\s*:?\s*([^\n]+)", text)
    if currency:
        low = currency.lower()
        currency = ("USD" if ("$" in low or "dollar" in low or "usd" in low) else
                    "EUR" if ("€" in low or "eur" in low) else
                    "GBP" if ("£" in low or "gbp" in low or "pound" in low) else currency)
    else:
        currency = "€" if "€" in text else "£" if "£" in text else "$" if "$" in text else None

    tax_rate = None
    if tax_line and (m := re.search(r"(\d+(?:[.,]\d+)?)\s*%", tax_line)):
        tax_rate = m.group(1) + "%"
    discount = _last_money(discount_line) if discount_line else None
    if discount:
        discount = discount.strip("()").lstrip("-")

    return {
        "invoice_number": _find(r"invoice\s*(?:no\.?|number|#)\s*[:#]?\s*([A-Za-z0-9\-/_.]+)", text),
        "invoice_date": _find(r"(?:invoice date|date of issue|issue date)\s*:?\s*([^\n|]+)", text),
        "due_date": _find(r"(?:payment due|due date|due on)\s*:?\s*([^\n|]+)", text),
        "currency": currency,
        "purchase_order": _find(r"(?:\bPO\b|purchase order)\s*(?:number|no\.?|#)?\s*:?\s*([A-Z0-9][A-Z0-9\-]+)", text),
        "vendor": _parse_party(vendor_block),
        "bill_to": _parse_party(_block_after(lines, r"^(bill(ed)?\s*to|customer|sold\s*to)\s*:?")),
        "line_items": items,
        "subtotal": _last_money(subtotal_line) if subtotal_line else None,
        "discount_total": discount or "0",
        "tax_rate_percent": tax_rate,
        "tax_amount": (_last_money(tax_line) if tax_line else None) or "0",
        "shipping": (_last_money(ship_line) if ship_line else None) or "0",
        "total_amount": _last_money(total_line) if total_line else None,
    }


# --------------------------------------------------------------------------- #
# Results & audit
# --------------------------------------------------------------------------- #


class ExecutionStatus(StrEnum):
    SUCCESS = "SUCCESS"                                    # valid straight from Stage 1 (attempt 1,
                                                           # or a retry after an API-level error)
    SUCCESS_AFTER_REFLECTION = "SUCCESS_AFTER_REFLECTION"  # healed by stage 2
    SUCCESS_AFTER_REPAIR = "SUCCESS_AFTER_REPAIR"          # healed by stage 3
    DLQ_FAILED = "DLQ_FAILED"                              # routed to human review


class AuditEvent(BaseModel):
    timestamp: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    stage: str
    attempt: int
    outcome: str
    message: str = ""
    prompt: list[dict[str, str]] | None = None
    prompt_tokens_est: int | None = None
    raw_response: str | None = None
    errors: list[dict[str, Any]] = Field(default_factory=list)
    backoff_seconds: float | None = None


class ExtractionResult(BaseModel):
    execution_status: ExecutionStatus
    record: InvoiceRecord | None = None
    attempts: int
    reflection_enabled: bool
    backend: str
    source_name: str
    audit_log: list[AuditEvent]
    final_errors: list[dict[str, Any]] = Field(default_factory=list)
    reconciliation: ReconciliationReport
    dlq_entry_id: str | None = None
    warnings: list[str] = Field(default_factory=list)
    elapsed_seconds: float

    @property
    def ok(self) -> bool:
        return self.execution_status != ExecutionStatus.DLQ_FAILED

    def payload_json(self) -> dict[str, Any] | None:
        return self.record.model_dump(mode="json") if self.record else None


# --------------------------------------------------------------------------- #
# The engine
# --------------------------------------------------------------------------- #


class SchemaExtractor:
    def __init__(self, backend: LLMBackend, *, max_retries: int = 3,
                 reflection_enabled: bool = True, dlq: DeadLetterQueue | None = None,
                 backoff_base: float = 0.5, backoff_max: float = 8.0,
                 sleep: Callable[[float], None] = time.sleep,
                 max_document_chars: int = 30_000, reflection_context_chars: int = 1_800,
                 on_event: Callable[[AuditEvent], None] | None = None) -> None:
        if max_retries < 0:
            raise ValueError("max_retries must be >= 0")
        self.backend = backend
        self.max_retries = max_retries          # corrective retries AFTER attempt 1
        self.reflection_enabled = reflection_enabled
        self.dlq = dlq or DeadLetterQueue(os.getenv("DLQ_PATH", "dlq/dead_letters.jsonl"))
        self.backoff_base = backoff_base
        self.backoff_max = backoff_max
        self.sleep = sleep
        self.max_document_chars = max_document_chars
        self.reflection_context_chars = reflection_context_chars
        self.on_event = on_event  # live progress hook for UIs; must not break extraction

    # -- validation ---------------------------------------------------------- #

    @staticmethod
    def validate_raw(raw: str) -> tuple[InvoiceRecord | None, list[FieldError], Any]:
        """Strict parse: ``json.loads`` + ``InvoiceRecord.model_validate``.
        Returns (record, errors, parsed_object_or_None)."""
        try:
            obj = json.loads(raw)
        except (json.JSONDecodeError, TypeError) as exc:
            return None, json_decode_error(exc, str(raw)), None
        return SchemaExtractor.validate_obj(obj)

    @staticmethod
    def validate_obj(obj: Any) -> tuple[InvoiceRecord | None, list[FieldError], Any]:
        if not isinstance(obj, dict):
            return None, [FieldError("<root>", "model_type",
                                     f"expected a JSON object, got {type(obj).__name__}",
                                     str(obj)[:160])], obj
        try:
            return InvoiceRecord.model_validate(obj), [], obj
        except ValidationError as exc:
            return None, format_validation_errors(exc), obj

    def _backoff(self, retry_index: int) -> float:
        delay = min(self.backoff_max, self.backoff_base * (2 ** (retry_index - 1)))
        return round(delay * (0.5 + random.random() / 2), 3)  # jitter in [50%, 100%]

    # -- main entry ------------------------------------------------------------ #

    def extract(self, document: str, source_name: str = "document") -> ExtractionResult:
        started = time.perf_counter()
        audit: list[AuditEvent] = []
        raw_payloads: list[str] = []
        last_obj: Any = None
        errors: list[FieldError] = []
        attempt = 1

        if not document or not document.strip():
            errors = [FieldError("<document>", "empty_document", "document has no text", "")]
            self._log(audit, AuditEvent(stage="input", attempt=0, outcome="rejected",
                                    message="Empty document"))
            return self._to_dlq(document or "", source_name, raw_payloads, errors, audit,
                                last_obj, started, attempt=0, reason="empty document")

        # ---------------- Stage 1: constrained decoding --------------------- #
        messages = build_initial_messages(document, self.max_document_chars)
        record, errors, last_obj, raw = self._attempt(messages, "extract", "stage1_constrained_decoding",
                                                      attempt, audit, raw_payloads)
        if record:
            return self._success(ExecutionStatus.SUCCESS, record, attempt, audit, source_name, started)

        # ---------------- Stage 2: reflection loop -------------------------- #
        if self.reflection_enabled:
            for retry in range(1, self.max_retries + 1):
                attempt += 1
                delay = self._backoff(retry)
                self.sleep(delay)
                if not raw_payloads:
                    # Every call so far failed at the API level (timeout, 5xx...):
                    # there is no output to reflect on, so a corrective prompt
                    # would lack the document. Re-send the original extraction.
                    record, new_errors, obj, raw = self._attempt(
                        messages, "extract", "stage1_constrained_decoding", attempt, audit,
                        raw_payloads, backoff=delay)
                    success_status = ExecutionStatus.SUCCESS
                else:
                    context = select_relevant_context(document, errors,
                                                      max_chars=self.reflection_context_chars)
                    r_messages = build_reflection_messages(previous_output=raw_payloads[-1], errors=errors,
                                                           context_excerpt=context, attempt=retry)
                    record, new_errors, obj, raw = self._attempt(
                        r_messages, "reflect", "stage2_reflection", attempt, audit, raw_payloads,
                        backoff=delay)
                    success_status = ExecutionStatus.SUCCESS_AFTER_REFLECTION
                if obj is not None or new_errors[0].type != "llm_error":
                    # An API error on a retry keeps the last real validation errors.
                    errors, last_obj = new_errors, obj if obj is not None else last_obj
                if record:
                    return self._success(success_status, record, attempt, audit, source_name, started)
        else:
            self._log(audit, AuditEvent(stage="stage2_reflection", attempt=attempt, outcome="skipped",
                                    message="Reflection loop disabled by configuration"))

        # ---------------- Stage 3: heuristic repair ------------------------- #
        for idx, candidate_raw in enumerate(reversed(raw_payloads)):
            repaired = heuristic_repair(candidate_raw)
            if repaired is None:
                self._log(audit, AuditEvent(stage="stage3_heuristic_repair", attempt=attempt,
                                        outcome="unrepairable",
                                        message=f"Payload #{len(raw_payloads) - idx}: no JSON object recoverable",
                                        raw_response=candidate_raw[:2000]))
                continue
            record, rep_errors, obj = self.validate_obj(repaired)
            if record:
                self._log(audit, AuditEvent(stage="stage3_heuristic_repair", attempt=attempt, outcome="repaired",
                                        message=f"json_repair recovered payload #{len(raw_payloads) - idx} "
                                                "and it passed full validation",
                                        raw_response=candidate_raw[:2000]))
                return self._success(ExecutionStatus.SUCCESS_AFTER_REPAIR, record, attempt, audit,
                                     source_name, started,
                                     warnings=["Record recovered by heuristic JSON repair; review recommended."])
            self._log(audit, AuditEvent(stage="stage3_heuristic_repair", attempt=attempt,
                                    outcome="validation_failed",
                                    message=f"Repaired payload #{len(raw_payloads) - idx} still invalid",
                                    errors=[e.as_dict() for e in rep_errors]))
            if idx == 0:
                # The repaired latest payload gives reviewers field-level errors
                # instead of a bare "invalid JSON".
                last_obj, errors = obj, rep_errors

        return self._to_dlq(document, source_name, raw_payloads, errors, audit, last_obj, started,
                            attempt=attempt, reason="exhausted constrained decoding, reflection and repair")

    async def aextract(self, document: str, source_name: str = "document") -> ExtractionResult:
        """Async wrapper for FastAPI / Chainlit callers (runs in a worker thread)."""
        return await asyncio.to_thread(self.extract, document, source_name)

    # -- helpers ----------------------------------------------------------------- #

    def _log(self, audit: list[AuditEvent], event: AuditEvent) -> None:
        audit.append(event)
        logger.info("[%s] attempt=%s outcome=%s %s", event.stage, event.attempt, event.outcome, event.message)
        if self.on_event:
            try:
                self.on_event(event)
            except Exception:  # a broken UI callback must never kill the pipeline
                logger.exception("on_event callback failed")

    def _attempt(self, messages, phase, stage, attempt, audit, raw_payloads, backoff=None):
        prompt_tokens = estimate_tokens(messages)
        logged_prompt = messages if phase == "reflect" else _redact_document(messages)
        try:
            raw = self.backend.generate(messages, phase=phase)
        except Exception as exc:  # API errors, timeouts, refusals never crash the worker
            err = FieldError("<llm>", "llm_error", f"{type(exc).__name__}: {exc}", "")
            self._log(audit, AuditEvent(stage=stage, attempt=attempt, outcome="llm_error",
                                    message=err.msg, prompt=logged_prompt,
                                    prompt_tokens_est=prompt_tokens, errors=[err.as_dict()],
                                    backoff_seconds=backoff))
            return None, [err], None, ""
        raw = raw if isinstance(raw, str) else str(raw)
        raw_payloads.append(raw)
        record, errors, obj = self.validate_raw(raw)
        self._log(audit, AuditEvent(
            stage=stage, attempt=attempt, outcome="valid" if record else "validation_failed",
            message=("Payload passed strict schema + reconciliation validation" if record
                     else f"{len(errors)} validation error(s)"),
            prompt=logged_prompt, prompt_tokens_est=prompt_tokens, raw_response=raw[:4000],
            errors=[e.as_dict() for e in errors], backoff_seconds=backoff))
        return record, errors, obj, raw

    def _success(self, status, record, attempt, audit, source_name, started, warnings=None):
        return ExtractionResult(
            execution_status=status, record=record, attempts=attempt,
            reflection_enabled=self.reflection_enabled, backend=self.backend.name,
            source_name=source_name, audit_log=audit, reconciliation=reconcile(record),
            warnings=warnings or [], elapsed_seconds=round(time.perf_counter() - started, 3))

    def _to_dlq(self, document, source_name, raw_payloads, errors, audit, last_obj, started,
                *, attempt, reason):
        err_dicts = [e.as_dict() for e in errors]
        entry = None
        try:
            entry = self.dlq.push(document=document, source_name=source_name, raw_payloads=raw_payloads,
                                  errors=err_dicts, audit_log=[a.model_dump() for a in audit], reason=reason)
            self._log(audit, AuditEvent(stage="dlq", attempt=attempt, outcome="routed_to_dlq",
                                    message=f"Written to {self.dlq.path} as {entry['dlq_id']} ({reason})",
                                    errors=err_dicts))
        except OSError as exc:  # disk full / read-only FS: still don't crash, but say so loudly
            logger.error("DLQ write failed: %s", exc)
            self._log(audit, AuditEvent(stage="dlq", attempt=attempt, outcome="dlq_write_failed",
                                    message=f"Could not persist DLQ entry: {exc}", errors=err_dicts))
        return ExtractionResult(
            execution_status=ExecutionStatus.DLQ_FAILED, record=None, attempts=attempt,
            reflection_enabled=self.reflection_enabled, backend=self.backend.name,
            source_name=source_name, audit_log=audit, final_errors=err_dicts,
            reconciliation=reconcile(last_obj if isinstance(last_obj, dict) else None),
            dlq_entry_id=entry["dlq_id"] if entry else None,
            elapsed_seconds=round(time.perf_counter() - started, 3))


def _redact_document(messages: list[dict[str, str]]) -> list[dict[str, str]]:
    """Keep audit logs small: replace the embedded document with its size."""
    out = []
    for m in messages:
        content = re.sub(r"<document>\n(.*)\n</document>",
                         lambda mm: f"<document>[{len(mm.group(1))} chars omitted from audit log]</document>",
                         m["content"], flags=re.S)
        out.append({"role": m["role"], "content": content})
    return out


def explain_llm_errors(errors: list[dict[str, Any]]) -> str | None:
    """Plain-English fix for API-level failures (bad key, model, no credit...).
    Returns None when the failure was a validation problem, not an API one."""
    msgs = [str(e.get("msg", "")) for e in errors if e.get("type") == "llm_error"]
    if not msgs:
        return None
    text = " ".join(msgs).lower()
    if "insufficient_quota" in text:
        return ("Your OpenAI account has no credit left. Add credit at "
                "platform.openai.com → Settings → Billing, then try again.")
    if "authenticationerror" in text or "error code: 401" in text:
        return ("OpenAI rejected the API key. Copy the key again from platform.openai.com/api-keys "
                "and update it in your secrets / .env file (keep the quotes in secrets).")
    if "model_not_found" in text or "notfounderror" in text:
        return ("That model name is not available to your OpenAI account. Type a different model in "
                "the sidebar's Model box (for example gpt-4.1-mini) and run again.")
    if "permissiondeniederror" in text or "error code: 403" in text:
        return ("Your API key is not allowed to use this model or project. Check the key's project "
                "permissions at platform.openai.com/api-keys.")
    if "ratelimiterror" in text or "error code: 429" in text:
        return "OpenAI is rate-limiting this key. Wait a minute and run again."
    if "connection" in text or "timeout" in text:
        return "Could not reach OpenAI (network problem or timeout). Try again in a moment."
    if "refusal" in text:
        return "The model refused to process this document."
    return f"The OpenAI call failed: {msgs[-1][:200]}"


def default_backend(prefer_openai: bool = True, inject_fault: bool = False) -> LLMBackend:
    if prefer_openai and os.getenv("OPENAI_API_KEY"):
        return OpenAIBackend()
    return HeuristicBackend(inject_fault=inject_fault)
