"""Parsing, schema-constraint and reconciliation tests (Tests 1-3 + pre-parsers)."""

from __future__ import annotations

import ast
import json
from datetime import date
from decimal import Decimal
from pathlib import Path

import pytest
from pydantic import ValidationError

from src.extractor import (
    ExecutionStatus,
    HeuristicBackend,
    ScriptedBackend,
    load_path,
    to_openai_strict_schema,
)
from src.schemas import (
    InvoiceRecord,
    LineItem,
    parse_flexible_date,
    parse_money,
    parse_percent,
    reconcile,
)
from tests.conftest import SAMPLES

# --------------------------------------------------------------------------- #
# Test 1: golden document extraction
# --------------------------------------------------------------------------- #


def test_golden_pdf_parses_on_first_attempt_with_zero_errors(make_extractor):
    """Real PDF -> pypdf text -> offline backend -> strict validation, attempt 1."""
    text = load_path(SAMPLES / "golden_invoice.pdf")
    result = make_extractor(HeuristicBackend()).extract(text, "golden_invoice.pdf")

    assert result.execution_status == ExecutionStatus.SUCCESS
    assert result.attempts == 1
    assert result.final_errors == []
    assert all(e.errors == [] for e in result.audit_log)
    assert result.record.invoice_number == "ACME-1001"
    assert result.record.total_amount == Decimal("90.44")
    assert result.reconciliation.matches is True


def test_golden_payload_from_mock_llm_parses_on_first_attempt(make_extractor, golden_json):
    backend = ScriptedBackend([golden_json])
    result = make_extractor(backend).extract("Invoice ACME-1001 ... Total 90.44", "mock")
    assert result.execution_status == ExecutionStatus.SUCCESS
    assert result.attempts == 1 and len(backend.calls) == 1
    assert result.final_errors == []


@pytest.mark.parametrize("sample", ["invoice_messy.pdf", "vendor_contract.html"])
def test_messy_samples_are_normalised(make_extractor, sample):
    result = make_extractor(HeuristicBackend()).extract(load_path(SAMPLES / sample), sample)
    assert result.execution_status == ExecutionStatus.SUCCESS, result.final_errors
    assert result.reconciliation.matches


def test_messy_pdf_values_are_cleaned(make_extractor):
    rec = make_extractor(HeuristicBackend()).extract(load_path(SAMPLES / "invoice_messy.pdf")).record
    assert rec.invoice_number == "INV-2024-0042"          # not stripped to "-2024-0042"
    assert rec.invoice_date == date(2024, 10, 12)          # "12th of Oct, 2024"
    assert rec.due_date == date(2024, 11, 11)              # "Nov 11 2024"
    assert rec.currency == "USD"                           # "US Dollars ($)"
    assert rec.line_items[1].unit_price == Decimal("1249.50")  # "$1,249.50"
    assert rec.discount_total == Decimal("174.70")         # "($174.70)"
    assert rec.tax_rate_percent == Decimal("8.25")         # "8.25%"


# --------------------------------------------------------------------------- #
# Test 2: schema constraint assertions
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("quantity", [0, -1, "0", "-3"])
def test_non_positive_quantity_is_rejected(quantity):
    with pytest.raises(ValidationError) as exc:
        LineItem.model_validate({"description": "Widget", "quantity": quantity,
                                 "unit_price": 1, "line_total": 0})
    assert any(e["loc"] == ("quantity",) and e["type"] == "greater_than" for e in exc.value.errors())


def test_negative_total_is_rejected(golden_payload):
    golden_payload["total_amount"] = -90.44
    with pytest.raises(ValidationError) as exc:
        InvoiceRecord.model_validate(golden_payload)
    assert any(e["loc"] == ("total_amount",) for e in exc.value.errors())


def test_negative_line_money_is_rejected():
    with pytest.raises(ValidationError) as exc:
        LineItem.model_validate({"description": "Refund", "quantity": 1,
                                 "unit_price": "-$5.00", "line_total": "-$5.00"})
    locs = {e["loc"] for e in exc.value.errors()}
    assert ("unit_price",) in locs and ("line_total",) in locs


@pytest.mark.parametrize("field,value", [
    ("currency", "DOGECOIN"),             # invalid enum
    ("invoice_date", "the day after"),     # unparseable date
    ("invoice_number", "has spaces & !"),  # regex
    ("tax_rate_percent", "120%"),          # out of 0-100
])
def test_field_level_constraints(golden_payload, field, value):
    golden_payload[field] = value
    with pytest.raises(ValidationError) as exc:
        InvoiceRecord.model_validate(golden_payload)
    assert any(e["loc"][0] == field for e in exc.value.errors())


def test_hallucinated_extra_keys_are_rejected(golden_payload):
    golden_payload["loyalty_bonus"] = 12.0
    with pytest.raises(ValidationError) as exc:
        InvoiceRecord.model_validate(golden_payload)
    assert exc.value.errors()[0]["type"] == "extra_forbidden"


def test_empty_line_items_rejected(golden_payload):
    golden_payload["line_items"] = []
    with pytest.raises(ValidationError):
        InvoiceRecord.model_validate(golden_payload)


def test_line_math_must_hold():
    with pytest.raises(ValidationError, match="line_total"):
        LineItem.model_validate({"description": "Bolts", "quantity": 4,
                                 "unit_price": 12.5, "line_total": 60})


# --------------------------------------------------------------------------- #
# Test 3: cross-field reconciliation
# --------------------------------------------------------------------------- #


def test_line_items_not_summing_to_total_fails(golden_payload):
    golden_payload["total_amount"] = 120.00          # lines + tax = 90.44
    with pytest.raises(ValidationError, match="reconciliation failed"):
        InvoiceRecord.model_validate(golden_payload)
    report = reconcile(golden_payload)
    assert report.matches is False and report.difference == Decimal("29.56")


def test_hallucinated_discount_breaks_reconciliation(golden_payload):
    golden_payload["discount_total"] = 10
    with pytest.raises(ValidationError, match="reconciliation failed"):
        InvoiceRecord.model_validate(golden_payload)


def test_reconciliation_within_tolerance_passes(golden_payload):
    golden_payload["total_amount"] = 90.46            # +0.02 is inside tolerance
    assert InvoiceRecord.model_validate(golden_payload).total_amount == Decimal("90.46")
    golden_payload["total_amount"] = 90.47            # +0.03 is not
    with pytest.raises(ValidationError):
        InvoiceRecord.model_validate(golden_payload)


def test_subtotal_mismatch_and_due_before_issue(golden_payload):
    golden_payload["subtotal"] = 70
    golden_payload["due_date"] = "2024-08-01"
    with pytest.raises(ValidationError) as exc:
        InvoiceRecord.model_validate(golden_payload)
    msg = str(exc.value)
    assert "does not match subtotal" in msg and "before invoice_date" in msg


# --------------------------------------------------------------------------- #
# Anti-pattern #4: date & type coercion pre-parsers
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("raw,expected", [
    ("12th of Oct, 2024", date(2024, 10, 12)),
    ("Oct 12 2024", date(2024, 10, 12)),
    ("October 1st, 2024", date(2024, 10, 1)),
    ("3 March 2025", date(2025, 3, 3)),
    ("12-Oct-2024", date(2024, 10, 12)),
    ("2024-10-12", date(2024, 10, 12)),
    ("2024-10-12T09:30:00Z", date(2024, 10, 12)),
    ("2024/10/12", date(2024, 10, 12)),
    ("10/12/2024", date(2024, 10, 12)),     # US month-first default
    ("31/12/2024", date(2024, 12, 31)),     # unambiguous day-first
])
def test_flexible_date_parser(raw, expected):
    assert parse_flexible_date(raw) == expected


@pytest.mark.parametrize("raw", ["31/31/2024", "2024-13-45", "sometime soon", ""])
def test_unparseable_dates_pass_through_for_pydantic_to_reject(raw):
    assert parse_flexible_date(raw) == raw


@pytest.mark.parametrize("raw,expected", [
    ("$1,249.50", Decimal("1249.50")),
    ("USD 1,249.50", Decimal("1249.50")),
    ("1.249,50 €", Decimal("1249.50")),
    ("12,5", Decimal("12.50")),
    ("(174.70)", Decimal("-174.70")),
    ("£ 3 494.00", Decimal("3494.00")),
    (45, Decimal("45.00")),
    (0.1 + 0.2, Decimal("0.30")),           # no float drift
])
def test_money_parser(raw, expected):
    assert parse_money(raw) == expected


def test_money_parser_does_not_invent_zero():
    assert parse_money("N/A") == "N/A"      # left for Pydantic to reject, not coerced to 0


@pytest.mark.parametrize("raw,expected", [("8.25%", Decimal("8.25")), ("21 %", Decimal("21")),
                                          (0.0825, Decimal("8.25")), (19, Decimal("19"))])
def test_percent_parser(raw, expected):
    assert parse_percent(raw) == expected


# --------------------------------------------------------------------------- #
# Anti-pattern #1: no Pydantic v1 syntax anywhere in src/
# --------------------------------------------------------------------------- #


def test_no_pydantic_v1_api_in_source():
    banned_calls = {"dict", "json", "parse_obj", "parse_raw", "schema", "copy"}
    banned_decorators = {"validator", "root_validator"}
    for path in Path("src").glob("*.py"):
        tree = ast.parse(path.read_text())
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module and node.module.startswith("pydantic"):
                names = {a.name for a in node.names}
                assert not names & banned_decorators, f"{path}: v1 import {names & banned_decorators}"
                assert node.module != "pydantic.v1", f"{path}: imports pydantic.v1"
            if isinstance(node, ast.ClassDef):
                assert not any(isinstance(b, ast.ClassDef) and b.name == "Config" for b in node.body), \
                    f"{path}: v1 'class Config' in {node.name}"
            if (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                    and node.func.attr in banned_calls and not node.args and not node.keywords
                    and isinstance(node.func.value, ast.Name) and node.func.value.id in {"record", "self", "model"}):
                pytest.fail(f"{path}:{node.lineno}: v1-style .{node.func.attr}()")


# --------------------------------------------------------------------------- #
# Stage 1 schema handed to the constrained decoder
# --------------------------------------------------------------------------- #


def test_openai_strict_schema_is_closed_and_fully_required():
    schema = to_openai_strict_schema(InvoiceRecord)
    text = json.dumps(schema)
    assert '"default"' not in text and '"ge"' not in text

    def objects(node):
        if isinstance(node, dict):
            if node.get("type") == "object" and "properties" in node:
                yield node
            for v in node.values():
                yield from objects(v)
        elif isinstance(node, list):
            for v in node:
                yield from objects(v)

    objs = list(objects(schema))
    assert len(objs) >= 4  # InvoiceRecord, Party, Address, LineItem
    for obj in objs:
        assert obj["additionalProperties"] is False
        assert set(obj["required"]) == set(obj["properties"])
    assert schema["$defs"]["LineItem"]["properties"]["quantity"]["exclusiveMinimum"] == 0


def test_openai_strict_schema_uses_only_supported_keywords():
    """OpenAI strict mode rejects $ref with sibling keys and unsupported
    keywords; a rejected schema would silently lose Stage 1 constrained decoding."""
    allowed = {"type", "properties", "required", "additionalProperties", "items", "anyOf", "enum",
               "const", "$ref", "$defs", "title", "description", "pattern", "format", "minimum",
               "maximum", "exclusiveMinimum", "exclusiveMaximum", "multipleOf", "minItems", "maxItems"}

    def check(node, path="#"):
        if isinstance(node, list):
            for i, item in enumerate(node):
                check(item, f"{path}/{i}")
            return
        if not isinstance(node, dict):
            return
        if "$ref" in node:
            assert set(node) == {"$ref"}, f"$ref with siblings at {path}: {node}"
        assert set(node) <= allowed, f"unsupported keyword(s) {set(node) - allowed} at {path}"
        for key in ("properties", "$defs"):
            for name, sub in node.get(key, {}).items():
                check(sub, f"{path}/{key}/{name}")
        for key in ("items", "anyOf"):
            if key in node:
                check(node[key], f"{path}/{key}")

    schema = to_openai_strict_schema(InvoiceRecord)
    check(schema)
    assert schema["properties"]["currency"]["enum"][0] == "USD"  # inlined, description kept
    assert "description" in schema["properties"]["currency"]
