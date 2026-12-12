# AI Prompt Log & Human-in-the-Loop Audit

This file records how the baseline was generated with an AI coding assistant, what the review found, and which tests keep each fix from regressing.

> **To the submitter:** sections 1–3 record what actually happened while this code was generated. Section 5 is yours: add your own review notes, any extra prompts you send, and anything you change by hand before submitting.

---

## 1. Generation prompt

**Tool:** Claude Code (agentic coding assistant)
**Prompt #1:** the full assignment brief (sections 1–4 plus Steps 1, 4, 5 and 6), including the explicit list of anti-patterns to avoid:

1. Pydantic v1 vs v2 syntax collisions
2. Context stuffing / token bloat in the retry loop
3. Loss of deterministic schema enforcement (silent all-`None` objects)
4. Date and type coercion fragility (no pre-parser for "12th of Oct, 2024")

The assistant scaffolded the project with `uv init` and `uv add`, wrote the schemas, engine, UI and tests, then **ran** the pipeline against the generated samples, ran the test suite, drove the Streamlit UI with Playwright, and built and ran the Docker image.

## 2. Defects found by executing the baseline (not by reading it)

| # | Symptom observed | Root cause | Fix | Guard |
|---|---|---|---|---|
| D1 | `invoice_messy.pdf` routed to the **DLQ**: `invoice_number` received `"-2024-0042"` | The invoice-number normaliser stripped a leading `inv` label even when it was part of the ID (`inv-2024-0042`) | The label is now only stripped when followed by `no`/`number`/`#`/`:` | `test_messy_pdf_values_are_cleaned` |
| D2 | HTML vendor and bill-to addresses came back as `null` | `BeautifulSoup.get_text("\n")` inserted blank lines between `<br>` lines, which split the address blocks | Blank lines are dropped in `html_to_text`; address blocks also stop at the next section header | `test_messy_samples_are_normalised[vendor_contract.html]` |
| D3 | The strict JSON schema contained raw `"ge": 0` keys, and the money bounds were not in the grammar | Pydantic renders `Field(ge=…)` inside `Annotated[...]` as non-standard keys | `to_openai_strict_schema` maps `ge/gt/le/lt` to `minimum/exclusiveMinimum/...` | `test_openai_strict_schema_is_closed_and_fully_required` |
| D4 | The DLQ entry for a truncated payload showed only `"<json>: invalid JSON"` | The final errors came from Stage 2 rather than from the more specific Stage 3 re-validation | The DLQ now records the field-level errors from the repaired payload | `test_repaired_but_incomplete_payload_is_not_returned` |
| D5 | The Docker build failed: the `ghcr.io` blob host was unreachable | `COPY --from=ghcr.io/astral-sh/uv` depends on GHCR | uv is installed from PyPI (`pip install uv`), which is more portable | Manual: `docker compose up --build` |
| D6 | Review against the OpenAI SDK's own strict-schema converter: `currency` was sent as `$ref` + `description`, and `minLength` was present | OpenAI strict mode rejects `$ref` with sibling keys; a 400 would have silently degraded Stage 1 to plain JSON mode (still validated, but no constrained decoding) | Converter inlines such `$ref`s, drops unsupported keywords from the grammar only, and the UI warns when a run used JSON mode | `test_openai_strict_schema_uses_only_supported_keywords` |

D1 is worth calling out. The pipeline **behaved correctly**: it refused to emit a malformed ID and routed the document to the DLQ instead of returning bad data. The DLQ entry showed the bug was in the normaliser, not in the pipeline.

## 3. Anti-pattern audit checklist

### AP-1 · Pydantic v1 / v2 collisions
* **Look for:** `@validator`, `@root_validator`, `class Config`, `.dict()`, `.json()`, `.parse_obj()`, `pydantic.v1`.
* **State:** only `field_validator`, `model_validator`, `BeforeValidator`/`AfterValidator`, `ConfigDict`, `model_validate`, `model_dump(mode="json")` and `model_json_schema` are used.
* **Guard:** `test_no_pydantic_v1_api_in_source` parses every `src/*.py` file with `ast` and fails on any v1 construct.

### AP-2 · Context stuffing in the retry loop
* **Look for:** the reflection prompt re-sending the whole document or the whole chat history on each retry.
* **State:** `build_reflection_messages` sends only:
  * the error diff (`render_error_diff`: path, received value, expectation);
  * the previous JSON, capped at 6k chars;
  * `select_relevant_context` output: keyword windows around the failing fields, capped at `reflection_context_chars` (1,800 by default, adjustable in the UI).
* The initial prompt also truncates very long documents (head + tail) at `max_document_chars`. Audit logs record the document's size, not its text.
* **Guard:**
  * `test_retry_prompt_does_not_resend_full_document`: the retry prompt must be under ¼ the size of the initial prompt, and it must not contain the boilerplate clauses.
  * `test_context_selection_is_targeted_and_capped`.

### AP-3 · Silent loss of schema enforcement
* **Look for:**
  * `try/except ValidationError: return Model.model_construct(...)`;
  * optional-everything schemas;
  * `json_repair` output returned without validation;
  * extra keys silently ignored.
* **State:**
  * Every success path goes through `InvoiceRecord.model_validate`. `json_repair` output is only a *candidate*.
  * `extra="forbid"` is set on every model.
  * Failure returns `DLQ_FAILED` with `record=None` and the full error list, and writes a JSONL DLQ entry.
  * A repair-based success is flagged with a warning.
* **Guard:** `test_repaired_but_incomplete_payload_is_not_returned`, `test_all_none_payload_is_rejected`, `test_hallucinated_extra_keys_are_rejected`, `test_irrecoverable_payload_routes_to_dlq_after_max_retries`.

### AP-4 · Date and type coercion fragility
* **Look for:** relying on Pydantic's ISO-only date parsing, `float(value.replace("$", ""))`, and float money.
* **State:**
  * `parse_flexible_date`, `parse_money`, `parse_percent` and `parse_currency` run as `BeforeValidator`s.
  * Unparseable input is passed through so that Pydantic produces a typed error for that exact field, which then drives the reflection loop.
  * Money uses `Decimal`.
* **Guard:** `test_flexible_date_parser` (10 formats), `test_unparseable_dates_pass_through_for_pydantic_to_reject`, `test_money_parser` (US/EU/parenthesised/float-drift), `test_money_parser_does_not_invent_zero`.

## 4. Other production risks reviewed

| Risk | Mitigation |
|---|---|
| An API exception crashes the worker | `_attempt` catches per attempt, logs `llm_error`, and continues; the outage case ends in the DLQ (`test_api_outage_routes_to_dlq_without_crashing`) |
| Unbounded retries / thundering herd | `max_retries` bound, exponential backoff with jitter, capped at 8 s, and an injectable sleeper for tests |
| Endpoint without strict-schema support | Degrades to `json_object` mode with the schema in the prompt, logs a warning, and still validates (`test_openai_backend_degrades_to_json_mode_on_schema_rejection`) |
| A broken UI callback kills extraction | `on_event` exceptions are caught and logged |
| DLQ write fails (disk full / read-only) | Logged as `dlq_write_failed`; the result is still `DLQ_FAILED` and nothing is raised |
| Secrets leak into the image or repo | `.env` is git- and docker-ignored, injected at runtime via `env_file` or the host's secret manager |

## 5. Submitter's review notes

_Add your own notes here, for example:_
- Prompts you sent after the first generation, and why
- Code you rewrote by hand
- Results of running the OpenAI backend live (model used, attempts, any reflection traces worth showing)
- What you would change for production (OCR stage, multi-invoice documents, a DLQ re-drive tool)
