"""Streamlit UI for the SchemaExtractor pipeline.

    uv run streamlit run src/app.py
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:  # `streamlit run src/app.py` puts src/ (not root) on the path
    sys.path.insert(0, str(ROOT))

from src.extractor import (  # noqa: E402
    CHAOS_RESPONSES,
    AuditEvent,
    DocumentLoadError,
    ExecutionStatus,
    ExtractionResult,
    HeuristicBackend,
    OpenAIBackend,
    SchemaExtractor,
    ScriptedBackend,
    explain_llm_errors,
    load_document,
)
from src.fallback import DeadLetterQueue  # noqa: E402

load_dotenv(ROOT / ".env")
try:  # Streamlit Community Cloud / HF Spaces secret manager
    for key in ("OPENAI_API_KEY", "OPENAI_MODEL", "OPENAI_BASE_URL"):
        if key in st.secrets and not os.getenv(key):
            os.environ[key] = str(st.secrets[key])
except Exception:  # no secrets.toml locally
    pass

SAMPLES = ROOT / "samples"
DLQ_PATH = Path(os.getenv("DLQ_PATH", ROOT / "dlq" / "dead_letters.jsonl"))

st.set_page_config(page_title="Structured Data Extractor", page_icon="🧾", layout="wide")

STATUS_STYLE = {
    ExecutionStatus.SUCCESS: ("✅", "#16a34a", "Valid on first attempt"),
    ExecutionStatus.SUCCESS_AFTER_REFLECTION: ("🔁", "#2563eb", "Self-healed by reflection loop"),
    ExecutionStatus.SUCCESS_AFTER_REPAIR: ("🛠️", "#d97706", "Recovered by heuristic repair: review advised"),
    ExecutionStatus.DLQ_FAILED: ("⛔", "#dc2626", "Routed to dead-letter queue for human review"),
}
STAGE_LABEL = {
    "input": "Input",
    "stage1_constrained_decoding": "Stage 1 · Constrained decoding",
    "stage2_reflection": "Stage 2 · Reflection",
    "stage3_heuristic_repair": "Stage 3 · Heuristic repair",
    "dlq": "Dead-letter queue",
}


def badge(text: str, color: str) -> str:
    return (f"<span style='background:{color};color:white;padding:4px 12px;border-radius:999px;"
            f"font-weight:600;font-size:0.95rem;display:inline-block;white-space:nowrap'>{text}</span>")


# --------------------------------------------------------------------------- #
# Sidebar
# --------------------------------------------------------------------------- #

with st.sidebar:
    st.header("⚙️ Pipeline settings")
    has_key = bool(os.getenv("OPENAI_API_KEY"))
    backend_choice = st.radio(
        "Extraction backend",
        ["OpenAI Structured Outputs", "Offline demo (no API key)"],
        index=0 if has_key else 1,
        help="OpenAI uses response_format=json_schema strict=True (token-level constrained decoding). "
             "The offline backend is a rule-based stand-in so the demo runs without credentials.",
    )
    if backend_choice.startswith("OpenAI"):
        model = st.text_input("Model", os.getenv("OPENAI_MODEL", "gpt-4o-mini"))
        if not has_key:
            typed = st.text_input("OPENAI_API_KEY (kept in this session only)", type="password")
            if typed:
                os.environ["OPENAI_API_KEY"] = typed
                has_key = True
        if not has_key:
            st.warning("No API key configured: add it to .env or the host's secret manager.")
    inject_fault = False
    if backend_choice.startswith("Offline"):
        inject_fault = st.checkbox(
            "Inject a fault on attempt 1", value=True,
            help="Drops the currency and emits an impossible date on the first extraction so you can "
                 "watch the reflection loop heal it on attempt 2.")

    reflection = st.toggle("Reflection self-correction loop", value=True)
    max_retries = st.slider("max_retries (corrective re-prompts)", 0, 5, 3, disabled=not reflection)
    ctx_chars = st.slider("Retry context budget (chars)", 400, 4000, 1800, step=200,
                          help="Only this many characters of *relevant* document lines are sent in each "
                               "corrective prompt: never the whole document.")
    st.divider()
    st.caption(f"DLQ file: `{DLQ_PATH.relative_to(ROOT) if DLQ_PATH.is_relative_to(ROOT) else DLQ_PATH}`")


def build_backend(chaos: bool):
    if chaos:
        return ScriptedBackend(CHAOS_RESPONSES)
    if backend_choice.startswith("OpenAI"):
        if not os.getenv("OPENAI_API_KEY"):
            st.error("OpenAI backend selected but no API key is configured.")
            st.stop()
        return OpenAIBackend(model=model)
    return HeuristicBackend(inject_fault=inject_fault)


# --------------------------------------------------------------------------- #
# Input
# --------------------------------------------------------------------------- #

st.title("🧾 Structured Data Extractor")
st.caption("Messy PDF / HTML → strictly typed Pydantic v2 `InvoiceRecord` · constrained decoding → "
           "reflection loop → heuristic repair → dead-letter queue")

tab_sample, tab_upload, tab_paste = st.tabs(["📂 Sample documents", "⬆️ Upload", "📋 Paste HTML / text"])
document_text: str | None = None
source_name = "document"

with tab_sample:
    samples = sorted(p.name for p in SAMPLES.glob("*") if p.suffix in {".pdf", ".html", ".txt"})
    pick = st.selectbox("Sample", samples, index=samples.index("invoice_messy.pdf")
                        if "invoice_messy.pdf" in samples else 0)
    use_sample = st.checkbox("Use this sample", value=True)
with tab_upload:
    upload = st.file_uploader("PDF, HTML or TXT", type=["pdf", "html", "htm", "txt"])
with tab_paste:
    pasted = st.text_area("Raw unstructured HTML or text", height=200,
                          placeholder="<table><tr><td>Invoice #...</td></tr></table>")

try:
    if upload is not None:
        document_text, source_name = load_document(upload.getvalue(), upload.name), upload.name
    elif pasted.strip():
        document_text, source_name = load_document(pasted, "pasted.html"), "pasted input"
    elif use_sample and pick:
        path = SAMPLES / pick
        document_text, source_name = load_document(path.read_bytes(), path.name), pick
except DocumentLoadError as exc:
    st.error(f"Could not load document: {exc}")

c1, c2, _ = st.columns([1, 1.4, 3])
run = c1.button("▶️ Extract", type="primary", disabled=document_text is None, use_container_width=True)
chaos = c2.button("💥 Simulate Edge Case Failure", use_container_width=True,
                  help="Feeds irrecoverable garbage LLM responses through the full pipeline to prove "
                       "it routes to the DLQ with execution_status=DLQ_FAILED instead of crashing.")

# --------------------------------------------------------------------------- #
# Run
# --------------------------------------------------------------------------- #

if run or chaos:
    doc = document_text or "(chaos simulation: unreadable scan)"
    with st.status("Running extraction pipeline…", expanded=True) as status_box:
        def on_event(ev: AuditEvent) -> None:
            icon = {"valid": "✅", "repaired": "🛠️", "routed_to_dlq": "⛔", "skipped": "⏭️"}.get(ev.outcome, "⚠️")
            status_box.write(f"{icon} **{STAGE_LABEL.get(ev.stage, ev.stage)}** · attempt {ev.attempt} · "
                             f"`{ev.outcome}` {ev.message}")
            if ev.backoff_seconds:
                status_box.caption(f"backoff {ev.backoff_seconds}s before this retry")

        extractor = SchemaExtractor(
            build_backend(chaos), max_retries=max_retries, reflection_enabled=reflection,
            dlq=DeadLetterQueue(DLQ_PATH), backoff_base=0.3, reflection_context_chars=ctx_chars,
            on_event=on_event)
        result: ExtractionResult = extractor.extract(doc, "CHAOS-SIMULATION" if chaos else source_name)
        status_box.update(label=f"Finished: {result.execution_status}", expanded=False,
                          state="error" if result.execution_status == ExecutionStatus.DLQ_FAILED else "complete")
    st.session_state["result"] = result
    st.session_state["doc"] = doc

result: ExtractionResult | None = st.session_state.get("result")

if result is None:
    if document_text:
        with st.expander("Preview of extracted document text", expanded=True):
            st.code(document_text, language="text")
    st.stop()

# --------------------------------------------------------------------------- #
# Results
# --------------------------------------------------------------------------- #

icon, color, desc = STATUS_STYLE[result.execution_status]
rec = result.reconciliation
st.divider()
h1, h2 = st.columns([2, 1])
h1.markdown(f"{badge(f'{icon} {result.execution_status}', color)} &nbsp; {desc}", unsafe_allow_html=True)
h2.markdown(
    badge("⚖️ Reconciled: line items match total", "#16a34a") if rec.matches
    else badge(f"⚖️ Not reconciled · {rec.note}", "#dc2626"), unsafe_allow_html=True)

m = st.columns(5)
m[0].metric("Attempts (LLM calls)", result.attempts)
m[1].metric("Reflection retries", sum(e.stage == "stage2_reflection" and e.outcome != "skipped"
                                      for e in result.audit_log))
m[2].metric("Backend", result.backend.split(" [")[0].split(":")[0], help=result.backend)
m[3].metric("Elapsed", f"{result.elapsed_seconds:.2f}s")
m[4].metric("Δ total vs computed", "n/a" if rec.difference is None else f"{rec.difference}")
for w in result.warnings:
    st.warning(w)
if fix := explain_llm_errors(result.final_errors):
    st.error(f"**OpenAI problem, not a bug in your document:** {fix}")
if "[json_object]" in result.backend:
    st.warning("The endpoint rejected the strict JSON schema, so this run used plain JSON mode "
               "(no token-level constrained decoding). Pydantic validation still applied.")

left, right = st.columns(2)
with left:
    st.subheader("📄 Raw document")
    st.code(st.session_state.get("doc", ""), language="text", height=520)
with right:
    if result.record:
        st.subheader("✅ Validated JSON payload")
        payload = result.payload_json()
        st.json(payload, expanded=2)
        st.download_button("Download JSON", json.dumps(payload, indent=2),
                           file_name=f"{result.record.invoice_number.replace('/', '_')}.json",
                           mime="application/json")
    else:
        st.subheader("⛔ No record emitted")
        why = ("Every OpenAI call failed" if explain_llm_errors(result.final_errors)
               else "Validation could not be satisfied")
        st.error(f"{why}. DLQ entry `{result.dlq_entry_id}` was written for human review. "
                 "No partial object is returned.")
        st.markdown("**Final validation errors**")
        st.dataframe(result.final_errors, use_container_width=True)

with st.expander("⚖️ Reconciliation report", expanded=not rec.matches):
    st.table({
        "Line-item sum": [str(rec.line_items_sum)], "− Discount": [str(rec.discount_total)],
        "+ Tax": [str(rec.tax_amount)], "+ Shipping": [str(rec.shipping)],
        "= Computed": [str(rec.computed_total)], "Extracted total": [str(rec.total_amount)],
        "Difference": [str(rec.difference)],
    })
    st.caption("Tolerance ±0.02. Enforced by `InvoiceRecord._reconcile` (a `model_validator`).")

a1, a2 = st.columns([3, 1])
a1.subheader("🧾 Audit log")
a2.download_button(
    "⬇️ Download full audit report", result.model_dump_json(indent=2),
    file_name=f"audit_{result.source_name.replace(' ', '_').replace('/', '_')}_{result.execution_status}.json",
    mime="application/json", use_container_width=True,
    help="Everything shown on this page: status, every attempt, error traces, prompts and raw model output.")
for i, ev in enumerate(result.audit_log, 1):
    ok = ev.outcome in {"valid", "repaired"}
    title = (f"{'✅' if ok else '⏭️' if ev.outcome == 'skipped' else '⛔' if ev.stage == 'dlq' else '⚠️'} "
             f"#{i} · {STAGE_LABEL.get(ev.stage, ev.stage)} · attempt {ev.attempt} · {ev.outcome}")
    with st.expander(title, expanded=(ev.stage == "stage2_reflection" and i <= 3)):
        st.write(ev.message)
        meta = []
        if ev.prompt_tokens_est:
            meta.append(f"prompt ≈ {ev.prompt_tokens_est} tokens")
        if ev.backoff_seconds:
            meta.append(f"backoff {ev.backoff_seconds}s")
        meta.append(ev.timestamp)
        st.caption(" · ".join(meta))
        if ev.errors:
            st.markdown("**Validation error trace**")
            st.dataframe(ev.errors, use_container_width=True)
        if ev.prompt:
            st.markdown("**Prompt dispatched**" + (" (corrective re-prompt)" if ev.stage == "stage2_reflection"
                                                    else " (document body omitted from log)"))
            for msg in ev.prompt:
                st.code(f"[{msg['role']}]\n{msg['content']}", language="markdown")
        if ev.raw_response:
            st.markdown("**Raw model response**")
            st.code(ev.raw_response, language="json")

with st.expander("📮 Dead-letter queue (pending human review)"):
    entries = DeadLetterQueue(DLQ_PATH).read_all()
    if not entries:
        st.write("Empty.")
    else:
        st.dataframe([{"dlq_id": e["dlq_id"], "timestamp": e["timestamp"], "source": e["source_name"],
                       "reason": e["reason"], "errors": len(e["final_errors"]), "status": e["status"]}
                      for e in reversed(entries)], use_container_width=True)
        st.download_button("Download DLQ (JSONL)", DLQ_PATH.read_text(encoding="utf-8"),
                           file_name="dead_letters.jsonl")
