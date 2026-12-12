"""Live end-to-end run against the real OpenAI API.

    uv run python scripts/live_run.py              # all samples, OpenAI
    uv run python scripts/live_run.py --offline    # dry run, no API key needed
    uv run python scripts/live_run.py --file my_invoice.pdf --model gpt-4.1-mini

Checks the API key and model first, then runs every sample through the full
pipeline, prints a summary, and saves the complete results (audit logs
included) to live_runs/ so you can keep them as evidence of the live run.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from dotenv import load_dotenv  # noqa: E402

from src.extractor import (  # noqa: E402
    DocumentLoadError,
    ExecutionStatus,
    HeuristicBackend,
    OpenAIBackend,
    SchemaExtractor,
    load_path,
)
from src.fallback import DeadLetterQueue  # noqa: E402

DEFAULT_SAMPLES = ["invoice_messy.pdf", "golden_invoice.pdf", "vendor_contract.html"]


def fail(msg: str) -> None:
    print(f"\n❌ {msg}\n")
    sys.exit(1)


def preflight(model: str) -> None:
    """Fail fast with a plain-English message instead of 4 failed attempts."""
    import openai

    key = os.getenv("OPENAI_API_KEY", "")
    if not key or key.startswith("sk-your-key"):
        fail("OPENAI_API_KEY is not set. Put it in the .env file (see .env.example).")
    client = openai.OpenAI(api_key=key, base_url=os.getenv("OPENAI_BASE_URL") or None, timeout=30)
    try:
        client.models.retrieve(model)
    except openai.AuthenticationError:
        fail("OpenAI rejected the API key (401). Copy it again from platform.openai.com/api-keys.")
    except openai.NotFoundError:
        fail(f"Model '{model}' is not available to your account. Set OPENAI_MODEL in .env "
             "to a model listed at platform.openai.com/docs/models (e.g. gpt-4.1-mini).")
    except openai.PermissionDeniedError as exc:
        fail(f"Your key does not have permission for this model/project: {exc}")
    except openai.APIConnectionError as exc:
        fail(f"Could not reach the OpenAI API (network/firewall?): {exc}")
    print(f"✅ API key works and model '{model}' is available.")


def hint_for(errors: list[dict]) -> str | None:
    text = json.dumps(errors).lower()
    if "insufficient_quota" in text:
        return "Your OpenAI account has no credit. Add billing at platform.openai.com/settings/organization/billing."
    if "ratelimit" in text or "429" in text:
        return "Rate limited by OpenAI. Wait a minute and run again."
    return None


def main() -> None:
    load_dotenv(ROOT / ".env")
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--file", action="append", help="Document to extract (repeatable). Default: the samples.")
    parser.add_argument("--model", default=os.getenv("OPENAI_MODEL", "gpt-4o-mini"))
    parser.add_argument("--max-retries", type=int, default=3)
    parser.add_argument("--no-reflection", action="store_true")
    parser.add_argument("--offline", action="store_true", help="Use the offline demo backend (no API calls)")
    args = parser.parse_args()

    files = [Path(f) for f in args.file] if args.file else [ROOT / "samples" / s for s in DEFAULT_SAMPLES]
    if not args.offline:
        preflight(args.model)

    out_dir = ROOT / "live_runs"
    out_dir.mkdir(exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    dlq = DeadLetterQueue(ROOT / "dlq" / "dead_letters.jsonl")
    report: list[dict] = []
    any_failed = False

    for path in files:
        print(f"\n── {path.name} " + "─" * max(0, 60 - len(path.name)))
        try:
            text = load_path(path)
        except (DocumentLoadError, OSError) as exc:
            print(f"   could not load: {exc}")
            any_failed = True
            continue
        backend = HeuristicBackend() if args.offline else OpenAIBackend(model=args.model)
        extractor = SchemaExtractor(backend, max_retries=args.max_retries,
                                    reflection_enabled=not args.no_reflection, dlq=dlq)
        result = extractor.extract(text, path.name)

        for ev in result.audit_log:
            errs = f" · {len(ev.errors)} error(s)" if ev.errors else ""
            print(f"   {ev.stage:<30} attempt {ev.attempt}  {ev.outcome}{errs}")
            for e in ev.errors[:4]:
                print(f"      ↳ {e['loc']}: {e['msg'][:110]}")
        rec = result.reconciliation
        print(f"   STATUS: {result.execution_status}   attempts={result.attempts}   backend={result.backend}")
        print(f"   reconciled: {'yes' if rec.matches else 'NO'}   total={rec.total_amount}   "
              f"computed={rec.computed_total}")
        if "[json_object]" in result.backend:
            print("   ⚠️  strict JSON schema was rejected; this run used plain JSON mode")
        if result.execution_status == ExecutionStatus.DLQ_FAILED:
            any_failed = True
            if hint := hint_for(result.final_errors):
                print(f"   💡 {hint}")
        report.append(result.model_dump(mode="json"))

    out = out_dir / f"{'offline' if args.offline else 'openai'}_{stamp}.json"
    out.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    print(f"\nFull results with audit logs saved to {out.relative_to(ROOT)}")
    sys.exit(1 if any_failed else 0)


if __name__ == "__main__":
    main()
