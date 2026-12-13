"""Reflection-loop, repair and DLQ tests (Tests 4-5 + anti-pattern guards)."""

from __future__ import annotations

import json

import openai
import pytest

from src.extractor import (
    CHAOS_RESPONSES,
    ExecutionStatus,
    HeuristicBackend,
    ScriptedBackend,
    load_path,
)
from src.fallback import FieldError, heuristic_repair, select_relevant_context
from tests.conftest import SAMPLES

# A long document: the totals sit at the end, surrounded by filler. Used to
# prove the retry prompt does NOT resend the full document.
FILLER = "\n".join(f"Clause {i}: The parties agree to boilerplate obligation number {i}." for i in range(400))
LONG_DOC = (
    "ACME OFFICE SUPPLIES GMBH\nInvoice Number: ACME-1001\nInvoice Date: 1st of Sep, 2024\n"
    "Currency: EUR\n" + FILLER +
    "\nA4-500 | A4 copy paper | 10 | 4.50 | 45.00\nPEN-BLK | Black gel pens | 5 | 6.20 | 31.00\n"
    "Subtotal: 76.00\nVAT (19%): 14.44\nTotal: 90.44\n"
)


# --------------------------------------------------------------------------- #
# Test 4: reflection loop heals on attempt 2
# --------------------------------------------------------------------------- #


def test_reflection_self_heals_on_attempt_2(make_extractor, golden_payload, golden_json):
    bad = dict(golden_payload)
    bad.pop("currency")                      # missing currency code
    bad["invoice_date"] = "31/31/2024"       # date format mismatch
    backend = ScriptedBackend([json.dumps(bad), golden_json])
    extractor = make_extractor(backend, max_retries=3)

    result = extractor.extract(LONG_DOC, "long_invoice.txt")

    assert result.execution_status == ExecutionStatus.SUCCESS_AFTER_REFLECTION
    assert result.attempts == 2
    assert result.record is not None and result.record.currency == "EUR"
    assert [c["phase"] for c in backend.calls] == ["extract", "reflect"]
    assert len(extractor.recorded_sleeps) == 1 and extractor.recorded_sleeps[0] > 0  # backoff applied

    stage1, stage2 = result.audit_log
    assert stage1.outcome == "validation_failed"
    assert {e["loc"] for e in stage1.errors} == {"currency", "invoice_date"}
    assert stage2.stage == "stage2_reflection" and stage2.outcome == "valid"

    # The corrective prompt carries the exact error diff...
    prompt = backend.calls[1]["messages"][-1]["content"]
    assert "field `currency` [missing]" in prompt
    assert "field `invoice_date`" in prompt and "31/31/2024" in prompt
    # ...plus the relevant source lines...
    assert "Currency: EUR" in prompt and "Invoice Date: 1st of Sep, 2024" in prompt


def test_retry_prompt_does_not_resend_full_document(make_extractor, golden_payload, golden_json):
    """Anti-pattern #2: no context stuffing in the retry loop."""
    bad = dict(golden_payload, currency=None)
    backend = ScriptedBackend([json.dumps(bad), golden_json])
    result = make_extractor(backend).extract(LONG_DOC)

    initial_prompt = "".join(m["content"] for m in backend.calls[0]["messages"])
    retry_prompt = "".join(m["content"] for m in backend.calls[1]["messages"])
    assert "Clause 200:" in initial_prompt                # full doc only on attempt 1
    assert "Clause 200:" not in retry_prompt              # boilerplate not resent
    assert len(retry_prompt) < len(initial_prompt) / 4
    assert result.audit_log[1].prompt_tokens_est < result.audit_log[0].prompt_tokens_est / 4


def test_context_selection_is_targeted_and_capped():
    errs = [FieldError("total_amount", "greater_than", "Input should be greater than 0", "-90.44")]
    ctx = select_relevant_context(LONG_DOC, errs, max_chars=300)
    assert "Total: 90.44" in ctx
    assert "Clause 17" not in ctx
    assert len(ctx) <= 300 + 60  # cap + truncation marker


def test_reflection_disabled_skips_stage2(make_extractor, golden_payload, golden_json):
    bad = dict(golden_payload, currency="DOGECOIN")
    backend = ScriptedBackend([json.dumps(bad), golden_json])
    result = make_extractor(backend, reflection_enabled=False).extract("doc")
    assert len(backend.calls) == 1
    assert result.execution_status == ExecutionStatus.DLQ_FAILED
    assert any(e.stage == "stage2_reflection" and e.outcome == "skipped" for e in result.audit_log)


def test_offline_fault_injection_demo_heals(make_extractor):
    text = load_path(SAMPLES / "invoice_messy.pdf")
    result = make_extractor(HeuristicBackend(inject_fault=True)).extract(text)
    assert result.execution_status == ExecutionStatus.SUCCESS_AFTER_REFLECTION
    assert result.attempts == 2


def test_transient_llm_errors_are_retried_not_crashing(make_extractor, golden_json):
    backend = ScriptedBackend([TimeoutError("upstream timeout"), golden_json])
    result = make_extractor(backend).extract(LONG_DOC)
    assert result.execution_status == ExecutionStatus.SUCCESS
    assert result.attempts == 2
    assert result.audit_log[0].outcome == "llm_error"
    # Nothing to reflect on after an API error: the retry must re-send the
    # original extraction prompt WITH the document, not a corrective prompt.
    assert [c["phase"] for c in backend.calls] == ["extract", "extract"]
    assert "Clause 200:" in backend.calls[1]["messages"][-1]["content"]


def test_api_error_mid_reflection_keeps_previous_output(make_extractor, golden_payload, golden_json):
    bad = json.dumps(dict(golden_payload, currency="DOGECOIN"))
    backend = ScriptedBackend([bad, TimeoutError("blip"), golden_json])
    result = make_extractor(backend).extract(LONG_DOC)
    assert result.execution_status == ExecutionStatus.SUCCESS_AFTER_REFLECTION
    assert [c["phase"] for c in backend.calls] == ["extract", "reflect", "reflect"]
    third = backend.calls[2]["messages"][-1]["content"]
    assert "DOGECOIN" in third and "field `currency`" in third  # still correcting the real error


@pytest.mark.parametrize("exc_text,expected", [
    ("AuthenticationError: Error code: 401 - invalid api key", "rejected the API key"),
    ("NotFoundError: Error code: 404 - {'code': 'model_not_found'}", "model name"),
    ("RateLimitError: Error code: 429 - {'code': 'insufficient_quota'}", "no credit"),
    ("APIConnectionError: Connection error.", "Could not reach OpenAI"),
])
def test_explain_llm_errors(exc_text, expected):
    from src.extractor import explain_llm_errors
    assert expected in explain_llm_errors([{"type": "llm_error", "msg": exc_text}])
    assert explain_llm_errors([{"type": "missing", "msg": "Field required"}]) is None


def test_openai_backend_uses_strict_json_schema(monkeypatch, golden_json):
    """Stage 1 request shape, without network: response_format must be strict json_schema."""
    from types import SimpleNamespace

    from src.extractor import OpenAIBackend

    captured = {}

    def fake_create(**kwargs):
        captured.update(kwargs)
        msg = SimpleNamespace(content=golden_json, refusal=None)
        return SimpleNamespace(choices=[SimpleNamespace(message=msg, finish_reason="stop")])

    backend = OpenAIBackend(model="test-model", api_key="sk-test")
    monkeypatch.setattr(backend.client.chat.completions, "create", fake_create)
    assert backend.generate([{"role": "system", "content": "x"}, {"role": "user", "content": "y"}],
                            phase="extract") == golden_json
    rf = captured["response_format"]
    assert rf["type"] == "json_schema" and rf["json_schema"]["strict"] is True
    assert captured["temperature"] == 0


def test_openai_backend_degrades_to_json_mode_on_schema_rejection(monkeypatch, golden_json):
    from types import SimpleNamespace

    import httpx

    from src.extractor import OpenAIBackend

    formats = []

    def fake_create(**kwargs):
        formats.append(kwargs["response_format"]["type"])
        if kwargs["response_format"]["type"] == "json_schema":
            req = httpx.Request("POST", "https://api.openai.com/v1/chat/completions")
            raise openai.BadRequestError("Invalid schema for response_format",
                                         response=httpx.Response(400, request=req), body=None)
        msg = SimpleNamespace(content=golden_json, refusal=None)
        return SimpleNamespace(choices=[SimpleNamespace(message=msg, finish_reason="stop")])

    backend = OpenAIBackend(model="legacy", api_key="sk-test")
    monkeypatch.setattr(backend.client.chat.completions, "create", fake_create)
    assert backend.generate([{"role": "system", "content": "x"}, {"role": "user", "content": "y"}],
                            phase="extract") == golden_json
    assert formats == ["json_schema", "json_object"] and backend.mode == "json_object"


# --------------------------------------------------------------------------- #
# Test 5: DLQ routing on hard failures
# --------------------------------------------------------------------------- #


def test_irrecoverable_payload_routes_to_dlq_after_max_retries(make_extractor, dlq):
    backend = ScriptedBackend(["total nonsense text, not json at all"])
    extractor = make_extractor(backend, max_retries=3)

    result = extractor.extract("Smudged unreadable scan ???", "scan_042.pdf")  # must not raise

    assert result.execution_status == "DLQ_FAILED"
    assert result.record is None
    assert len(backend.calls) == 1 + 3            # initial attempt + max_retries reflections
    assert result.attempts == 4
    assert len(extractor.recorded_sleeps) == 3
    assert result.final_errors and result.final_errors[0]["type"] == "json_invalid"

    entries = dlq.read_all()
    assert len(entries) == 1
    entry = entries[0]
    assert entry["dlq_id"] == result.dlq_entry_id
    assert entry["source_name"] == "scan_042.pdf"
    assert entry["failed_payloads"] == ["total nonsense text, not json at all"] * 4
    assert entry["status"] == "PENDING_HUMAN_REVIEW"
    assert result.audit_log[-1].stage == "dlq"


def test_chaos_responses_route_to_dlq(make_extractor, dlq):
    result = make_extractor(ScriptedBackend(CHAOS_RESPONSES)).extract("chaos")
    assert result.execution_status == ExecutionStatus.DLQ_FAILED
    assert len(dlq.read_all()) == 1


def test_api_outage_routes_to_dlq_without_crashing(make_extractor, dlq):
    result = make_extractor(ScriptedBackend([ConnectionError("API down")]), max_retries=2).extract("doc")
    assert result.execution_status == ExecutionStatus.DLQ_FAILED
    assert result.final_errors[0]["type"] == "llm_error"
    assert dlq.read_all()[0]["failed_payloads"] == []


def test_empty_document_goes_to_dlq(make_extractor):
    result = make_extractor(ScriptedBackend(["{}"])).extract("   ")
    assert result.execution_status == ExecutionStatus.DLQ_FAILED


# --------------------------------------------------------------------------- #
# Stage 3 + anti-pattern #3: no silent half-empty objects
# --------------------------------------------------------------------------- #


def test_heuristic_repair_recovers_broken_json(make_extractor, golden_json):
    broken = "```json\n" + golden_json[:-1] + ",}\n```"   # fences + trailing comma
    result = make_extractor(ScriptedBackend([broken]), reflection_enabled=False).extract("doc")
    assert result.execution_status == ExecutionStatus.SUCCESS_AFTER_REPAIR
    assert result.warnings, "repair must be flagged for review, not silent"


def test_repaired_but_incomplete_payload_is_not_returned(make_extractor, dlq):
    """json_repair can 'fix' syntax into a mostly-empty object; that must NOT
    leak out as a success with None fields."""
    truncated = '{"invoice_number": "ACME-1001", "line_items": ['
    assert heuristic_repair(truncated) is not None           # repair "succeeds" syntactically...
    result = make_extractor(ScriptedBackend([truncated]), max_retries=1).extract("doc")
    assert result.execution_status == ExecutionStatus.DLQ_FAILED  # ...but validation still gates it
    assert result.record is None and result.payload_json() is None
    missing = {e["loc"] for e in result.final_errors}
    assert {"invoice_date", "currency", "vendor", "total_amount"} <= missing


def test_all_none_payload_is_rejected(make_extractor):
    nulls = json.dumps({k: None for k in ["invoice_number", "invoice_date", "currency", "vendor",
                                           "bill_to", "line_items", "subtotal", "total_amount"]})
    result = make_extractor(ScriptedBackend([nulls]), max_retries=0).extract("doc")
    assert result.execution_status == ExecutionStatus.DLQ_FAILED
    assert len(result.final_errors) >= 8


@pytest.mark.asyncio
async def test_async_wrapper(make_extractor, golden_json):
    result = await make_extractor(ScriptedBackend([golden_json])).aextract("doc")
    assert result.execution_status == ExecutionStatus.SUCCESS
