# Structured Data Extractor

[![tests](https://github.com/abdis-lab/enterprisedata-extraction/actions/workflows/tests.yml/badge.svg)](https://github.com/abdis-lab/enterprisedata-extraction/actions/workflows/tests.yml)

**Live app:** https://8pvbhzgurjhhyuqdpyjrjg.streamlit.app/

A fault-tolerant pipeline that turns messy invoices (PDF scans with a text layer, raw HTML, pasted text) into **strictly typed, reconciled Pydantic v2 records**. It uses grammar-constrained decoding, a self-correcting reflection loop, heuristic JSON repair and a dead-letter queue (DLQ). A Streamlit UI makes every step auditable.

```
 PDF / HTML / text
        │  pypdf · BeautifulSoup (tables kept as "a | b | c" rows)
        ▼
 ┌──────────────────────────────┐   valid ─────────────────────────────► SUCCESS
 │ Stage 1  Constrained decoding│
 │ OpenAI response_format=      │
 │ json_schema, strict=True     │
 └──────────────┬───────────────┘
                │ ValidationError (exact field paths + inputs)
                ▼
 ┌──────────────────────────────┐   valid on retry n ──────────► SUCCESS_AFTER_REFLECTION
 │ Stage 2  Reflection loop     │   corrective prompt = error diff + previous JSON
 │ ≤ max_retries, exp. backoff  │   + ONLY the relevant document lines (≤ 1.8k chars)
 └──────────────┬───────────────┘
                │ still invalid / reflection disabled
                ▼
 ┌──────────────────────────────┐   repaired AND fully valid ──► SUCCESS_AFTER_REPAIR (+ warning)
 │ Stage 3  json_repair +       │
 │ full re-validation           │
 └──────────────┬───────────────┘
                │ nothing validates
                ▼
   dlq/dead_letters.jsonl  ──►  execution_status = "DLQ_FAILED", record = None (never half-empty)
```

## Project layout

```
structured-data-extractor/
├── pyproject.toml / uv.lock     # uv-managed, Python 3.11
├── requirements.txt            # exported from uv.lock for hosts that use pip
├── .env.example                 # OPENAI_API_KEY, OPENAI_MODEL, DLQ_PATH
├── Dockerfile / docker-compose.yml / .dockerignore
├── .streamlit/config.toml
├── ai_prompt_log.md             # human-in-the-loop audit log
├── samples/
│   ├── invoice_messy.pdf        # "$1,249.50", "12th of Oct, 2024", "($174.70)", "8.25%"
│   ├── golden_invoice.pdf       # clean, ISO dates: must pass on attempt 1
│   └── vendor_contract.html     # contract prose + EU formats "1.250,00 €", "12,5"
├── scripts/make_samples.py      # regenerates the samples (reportlab, dev group)
├── scripts/live_run.py          # live OpenAI run over the samples, saves results to live_runs/
├── src/
│   ├── schemas.py               # InvoiceRecord, Party, Address, LineItem + pre-parsers
│   ├── extractor.py             # loaders, backends, SchemaExtractor (3-stage pipeline)
│   ├── fallback.py              # error diffs, context selection, repair, DLQ
│   ├── app.py                   # Streamlit UI
│   └── api.py                   # optional FastAPI service (POST /extract, GET /dlq)
└── tests/
    ├── conftest.py
    ├── test_extraction.py       # Tests 1-3 + pre-parsers + v1-syntax guard
    └── test_fallbacks.py        # Tests 4-5 + token-bloat / silent-None guards
```

## Quick start

```bash
uv sync
```

```bash
cp .env.example .env    # add OPENAI_API_KEY (optional: offline demo works without it)
```

```bash
uv run streamlit run src/app.py
```

```bash
uv run pytest
```

Optional API:

```bash
uv run uvicorn src.api:app --reload
```

```bash
curl -F "file=@samples/vendor_contract.html" http://localhost:8000/extract
```

### Backends

| Backend | When | What it does |
|---|---|---|
| `OpenAIBackend` | `OPENAI_API_KEY` set | Stage 1 via **Structured Outputs**: `response_format={"type":"json_schema","strict":true}` built from `InvoiceRecord` by `to_openai_strict_schema()`. All objects are closed, all keys are required (optional fields become nullable), `ge`/`gt` are mapped to `minimum`/`exclusiveMinimum`, `$ref`s with sibling keys are inlined, and keywords strict mode does not accept (e.g. `minLength`) are dropped from the grammar (Pydantic still enforces them). If an endpoint rejects strict schemas, it falls back to `json_object` mode, logs it, and the UI shows a warning. Output is still Pydantic-validated. |
| `HeuristicBackend` | No key / offline demo | A rule-based stand-in for an LLM. It emits *raw messy strings* on purpose so the pre-parsers do real work. "Inject fault" corrupts attempt 1 (drops `currency`, emits `2024-13-45`) so you can watch the reflection loop heal it. **It is a demo simulator, not a general parser.** |
| `ScriptedBackend` | Tests, *Simulate Edge Case Failure* | Replays canned responses or exceptions deterministically. |

> **Why not instructor's built-in retries?** `instructor` is installed, as the brief requires, but the pipeline calls Structured Outputs directly. instructor's internal retry loop hides the intermediate attempts, while this project needs to log every attempt, error trace and corrective prompt, control the context in each retry, and route to a DLQ.

## Schema (`src/schemas.py`)

* `InvoiceRecord` → `Party` (vendor, bill_to) → `Address`, and `list[LineItem]` (min 1).
* **Field-level rules:** invoice-number regex, ISO-4217 `CurrencyCode` enum, ISO-3166 country, tax-ID regex, `quantity > 0`, non-negative money, `0 ≤ tax_rate_percent ≤ 100`, `extra="forbid"` (hallucinated keys are errors).
* **Pre-parsers** (`mode="before"`, unit-tested): `parse_flexible_date` ("12th of Oct, 2024", "Oct 12 2024", "3 March 2025", "31/12/2024"…), `parse_money` ("$1,249.50", "1.249,50 €", "(174.70)"), `parse_percent`, `parse_currency` ("$" / "US Dollars" → USD). Unparseable input is **passed through unchanged**, so Pydantic raises a precise, field-addressed error. Nothing is silently coerced to `None`/0.
* **Money is `Decimal`**, quantised to 2 places (no float drift).
* **Model validators:**
  * `LineItem`: `quantity × unit_price ≈ line_total`.
  * `InvoiceRecord._reconcile`: `Σ line_total ≈ subtotal`; `Σ line_total − discount + tax + shipping ≈ total_amount`; tax matches the rate; `due_date ≥ invoice_date`.
  * Tolerance for all checks: **±0.02**.

## Execution statuses

| `execution_status` | Meaning | `record` |
|---|---|---|
| `SUCCESS` | Valid on attempt 1 | ✅ |
| `SUCCESS_AFTER_REFLECTION` | Healed by a corrective re-prompt | ✅ |
| `SUCCESS_AFTER_REPAIR` | Recovered by `json_repair` + full re-validation (flagged with a warning) | ✅ |
| `DLQ_FAILED` | Nothing validated; written to the DLQ | `None` |

`max_retries` is the number of **corrective re-prompts after attempt 1**, so `max_retries=3` means up to 4 LLM calls. LLM/API exceptions (timeouts, rate limits, refusals) are caught per attempt and logged; they never crash the worker. If the DLQ write itself fails (e.g. disk full), that is logged as `dlq_write_failed` in the audit trail.

**DLQ entry** (`dlq/dead_letters.jsonl`, one JSON object per line) contains: `dlq_id`, `timestamp`, `source_name`, `document_sha256`, `document_preview`, `reason`, `failed_payloads` (every raw LLM output), `final_errors`, the full `audit_log`, and `status: PENDING_HUMAN_REVIEW`.

## UI (`src/app.py`)

* Input: sample picker, upload (PDF/HTML/TXT), or paste raw HTML/text.
* Sidebar: backend, model, **reflection loop on/off**, `max_retries`, retry-context budget, offline fault injection.
* **Live progress** (`st.status`, driven by `SchemaExtractor(on_event=...)`).
* **Side-by-side** raw document vs validated JSON (or the final error table when routed to the DLQ).
* **Reconciliation badge** (green/red) with a breakdown table.
* **Audit log:** one expander per attempt, showing the error trace, the exact corrective prompt dispatched, the raw model response, the token estimate and the backoff.
* **⬇️ Download full audit report** saves the whole result (status, every attempt, error traces, prompts, raw model output) as JSON: evidence of a live run without using a terminal.
* Plain-English error box when OpenAI itself fails (bad key, unknown model, no credit, network).
* **💥 Simulate Edge Case Failure** feeds irrecoverable garbage through the real pipeline and shows `DLQ_FAILED` plus the new DLQ row.

## Tests

`uv run pytest` runs 73 tests offline, with no network or API key needed:

| Required test | Where |
|---|---|
| 1 · Golden document on attempt 1, zero errors | `test_golden_pdf_parses_on_first_attempt_with_zero_errors` (real PDF → pypdf → pipeline) |
| 2 · `quantity ≤ 0`, negative totals rejected | `test_non_positive_quantity_is_rejected`, `test_negative_total_is_rejected`, … |
| 3 · Line items ≠ total fails | `test_line_items_not_summing_to_total_fails`, `test_hallucinated_discount_breaks_reconciliation` |
| 4 · Reflection heals on attempt 2 | `test_reflection_self_heals_on_attempt_2` (missing currency + `31/31/2024`) |
| 5 · DLQ after `max_retries=3`, no crash | `test_irrecoverable_payload_routes_to_dlq_after_max_retries` (asserts 4 calls, DLQ file contents) |

Anti-pattern guards: `test_no_pydantic_v1_api_in_source` (AST scan), `test_retry_prompt_does_not_resend_full_document`, `test_repaired_but_incomplete_payload_is_not_returned`, `test_all_none_payload_is_rejected`, and the date/money pre-parser tables. The OpenAI request shape (strict `json_schema`, `temperature=0`, and the fallback to `json_object`) is tested with a mocked client.

## Live OpenAI run

```bash
uv run python scripts/live_run.py
```

The script first checks that your key works and the model exists, and stops with a plain message if not. It then runs every sample through the full pipeline, prints each stage, attempt and validation error, and saves the complete results, audit logs included, to `live_runs/openai_<timestamp>.json`. Commit that file as evidence of the live run.

* `--offline` does a dry run without an API key.
* `--file path/to/invoice.pdf` runs your own document (repeatable).
* `--model gpt-4.1-mini` picks a model (or set `OPENAI_MODEL` in `.env`).

Check that each sample shows `backend=openai:<model> [json_schema_strict]`. That confirms Stage 1 used token-level constrained decoding.

## Deployment

### Option A: Streamlit Community Cloud
1. Push the repo to GitHub (`.env` is git-ignored).
2. On share.streamlit.io, create an app with main file `src/app.py` and Python 3.11.
3. Under **Settings → Secrets**, add:
   ```toml
   OPENAI_API_KEY = "sk-..."
   OPENAI_MODEL = "gpt-4o-mini"
   ```
   `app.py` copies `st.secrets` into the environment at startup. Dependencies come from the repo root (`requirements.txt`, exported from `uv.lock`). After changing dependencies, regenerate it with `uv export --no-dev --no-hashes --no-emit-project --format requirements-txt -o requirements.txt`.

### Option B: Hugging Face Spaces / Render / Railway (Docker)
Point the service at the `Dockerfile` (port **8501**) and set `OPENAI_API_KEY` in the provider's secret/env manager. For Hugging Face Spaces, choose the Docker SDK and add `app_port: 8501` to the Space's README front-matter.

### Option C: Local container
```bash
docker compose up --build
```
* UI: http://localhost:8501
* API: http://localhost:8000/docs
* The DLQ persists in the `dlq` named volume.
* Secrets come from `.env` at runtime and are never baked into the image.

## Known limitations

* Image-only PDFs (no text layer) are rejected with a clear message. Run OCR (e.g. `ocrmypdf`) first.
* Ambiguous numeric dates like `05/06/2024` default to US month-first. A first number above 12 is treated as day-first (`parse_flexible_date(day_first=True)` is available).
* One invoice per document.
* The tax check assumes tax is computed on `subtotal − discount`. Invoices that tax shipping will fail validation and go to reflection or the DLQ, which is intentional but strict.
* The OpenAI path is covered by mocked-client tests in CI. Run `scripts/live_run.py` with your own key for a live run.
