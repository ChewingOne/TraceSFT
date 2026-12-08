"""Re-run all 5 TraceSFT read-only assistant modes using an official standard LLM API.

Usage (official DeepSeek API example):
    export SFT_ASSISTANT_API_KEY="sk-..."
    export SFT_ASSISTANT_MODEL="deepseek-chat"
    # SFT_ASSISTANT_BASE_URL defaults to https://api.deepseek.com/v1/chat/completions
    python scripts/rerun_official_assistant.py --state-dir demo_workspace

Or with OpenAI official API:
    export SFT_ASSISTANT_API_KEY="sk-..."
    export SFT_ASSISTANT_BASE_URL="https://api.openai.com/v1"
    export SFT_ASSISTANT_MODEL="gpt-4o-mini"
    python scripts/rerun_official_assistant.py --state-dir demo_workspace
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from time import perf_counter

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from thesis_system.sft.assistant import _evidence, configured_endpoint, configured_model
from thesis_system.sft.experiments import ExperimentService
from thesis_system.storage.store import Store


PROMPTS = {
    "plan": (
        "Based on the frozen protocol and dev-split history only, summarize a reproducible "
        "follow-up experiment draft proposal with explicit budget placeholders where unapproved."
    ),
    "status": (
        "Summarize the execution status of this experiment across all jobs, optimizer steps, "
        "compute estimates, and cloud instance shutdown confirmations."
    ),
    "diagnosis": (
        "Using only dev-split feedback and verified optimizer consumption receipts, summarize "
        "the diagnosed failure patterns and distinguish lexical retrieval evidence from causality."
    ),
    "repair": (
        "Using only dev-split diagnosis, budgeted repair plans (B=32), and child publications, "
        "compare the static quality queue versus diagnosis-guided repair coverage and human audits."
    ),
    "results": (
        "Explain the 4-arm dev and holdout numeric accuracy, unit_confusion upper bounds, "
        "per-question transitions, and sample-size caveats based strictly on verified reports."
    ),
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--state-dir", type=Path, default=REPO_ROOT / "demo_workspace")
    parser.add_argument("--out", type=Path, default=REPO_ROOT / "demo_workspace" / "official_assistant_eval.json")
    parser.add_argument("--model", default=None, help="Override SFT_ASSISTANT_MODEL (e.g., deepseek-chat)")
    parser.add_argument("--base-url", default=None, help="Override SFT_ASSISTANT_BASE_URL")
    args = parser.parse_args()

    if args.model:
        os.environ["SFT_ASSISTANT_MODEL"] = args.model
    if args.base_url:
        os.environ["SFT_ASSISTANT_BASE_URL"] = args.base_url

    if not os.environ.get("SFT_ASSISTANT_API_KEY"):
        raise SystemExit(
            "ERROR: SFT_ASSISTANT_API_KEY is not set.\n"
            "Export an official API key (e.g., DeepSeek or OpenAI) and re-run."
        )

    store = Store(args.state_dir.resolve())
    service = ExperimentService(store)
    experiments = service.list_experiments()
    if not experiments:
        raise SystemExit(f"No experiments found in {args.state_dir}. Run scripts/build_demo_workspace.py first.")
    exp_id = experiments[0]["experiment_id"]
    exp = service.get_experiment(exp_id)

    summary = {
        "experiment_id": exp_id,
        "requested_model": configured_model(),
        "endpoint": configured_endpoint(),
        "modes": {},
    }
    print(f"Running 5-mode assistant audit on {exp_id[:20]} with {summary['requested_model']} @ {summary['endpoint']}")

    for mode, question in PROMPTS.items():
        raw_ev = service._assistant_evidence(exp, mode=mode)
        proj_ev = _evidence(raw_ev, mode)
        holdout_injected = sum(1 for row in proj_ev if row["data"].get("split") == "model_test")
        t0 = perf_counter()
        reply = service.ask(exp_id, question, mode=mode)
        elapsed = round(perf_counter() - t0, 2)
        valid_ids = set(reply["provenance"]["evidence_ids"])
        findings = reply.get("findings", [])
        cited_findings = sum(
            1 for f in findings if f.get("evidence_ids") and set(f["evidence_ids"]).issubset(valid_ids)
        )
        summary["modes"][mode] = {
            "elapsed_seconds": elapsed,
            "injected_evidence_count": len(proj_ev),
            "holdout_evidence_count": holdout_injected,
            "findings_count": len(findings),
            "valid_cited_findings": cited_findings,
            "suggestions_count": len(reply.get("suggestions", [])),
            "open_questions_count": len(reply.get("open_questions", [])),
            "prompt_tokens": reply["provenance"].get("prompt_tokens"),
            "generation_tokens": reply["provenance"].get("generation_tokens"),
            "reported_model": reply["provenance"].get("reported_model"),
            "endpoint_host": reply["provenance"].get("endpoint_host"),
            "message_id": reply["message_id"],
        }
        print(
            f"  [{mode:9s}] {elapsed:5.2f}s | ev={len(proj_ev):2d} (holdout={holdout_injected:2d}) "
            f"| cited={cited_findings}/{len(findings)} | model={reply['provenance'].get('reported_model')}"
        )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nSaved official 5-mode assistant audit report to {args.out}")


if __name__ == "__main__":
    main()
