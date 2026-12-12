from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest

from src.extractor import SchemaExtractor
from src.fallback import DeadLetterQueue

SAMPLES = Path(__file__).resolve().parent.parent / "samples"

GOLDEN_PAYLOAD = {
    "invoice_number": "ACME-1001",
    "invoice_date": "2024-09-01",
    "due_date": "2024-10-01",
    "currency": "EUR",
    "purchase_order": None,
    "vendor": {"name": "ACME Office Supplies GmbH",
               "address": {"street": "Friedrichstrasse 123", "city": "Berlin", "region": None,
                           "postal_code": "10117", "country": "DE"},
               "tax_id": "DE811907980"},
    "bill_to": {"name": "Globex Analytics AG", "address": None, "tax_id": None},
    "line_items": [
        {"description": "A4 copy paper, 500 sheets", "sku": "A4-500", "quantity": 10,
         "unit_price": 4.50, "line_total": 45.00},
        {"description": "Black gel pens (12 pack)", "sku": "PEN-BLK", "quantity": 5,
         "unit_price": 6.20, "line_total": 31.00},
    ],
    "subtotal": 76.00,
    "discount_total": 0,
    "tax_rate_percent": 19,
    "tax_amount": 14.44,
    "shipping": 0,
    "total_amount": 90.44,
}


@pytest.fixture
def golden_payload() -> dict:
    return copy.deepcopy(GOLDEN_PAYLOAD)


@pytest.fixture
def golden_json(golden_payload) -> str:
    return json.dumps(golden_payload)


@pytest.fixture
def dlq(tmp_path) -> DeadLetterQueue:
    return DeadLetterQueue(tmp_path / "dlq" / "dead_letters.jsonl")


@pytest.fixture
def make_extractor(dlq):
    """Factory with a no-op sleeper that records requested backoff delays."""
    def _make(backend, **kwargs):
        sleeps: list[float] = []
        ex = SchemaExtractor(backend, dlq=dlq, sleep=sleeps.append, **kwargs)
        ex.recorded_sleeps = sleeps  # type: ignore[attr-defined]
        return ex
    return _make
