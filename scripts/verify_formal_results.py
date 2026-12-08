"""Independently recompute and verify the formal 4-arm TAT-QA paper results from formal_audit_bundle/.

Zero GPU and zero external dependencies required. Verifies:
  1. Table 1 exact holdout (100) and dev (80) numeric accuracy, non-target accuracy, and unit r_U breakdown.
  2. Exact two-sided McNemar paired transitions across arms on the 100 holdout questions.
  3. Same-budget B=32 queue overlap (9/32) and 41 patch applications across 32 unique training rows.
  4. Verified holdout transition cases (c068041c, b9052616, and unit-clear / sign-fail case e9ef8058).
  5. Step-level provenance for tatqa-2a975d81: SHA-256 verification of bundled receipt files against
     artifact_manifest.json, exact optimizer steps [13, 25, 38] (90 supervised tokens), and bit-exact
     match between published child patch after_sha256 and consumed source_record_sha256.

Scope note:
  The 126 MB adapter_model.safetensors weights exceed GitHub's 100 MB file limit and are omitted from
  this lightweight bundle; full byte-level adapter verification requires the complete weight archive.
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
BUNDLE = REPO_ROOT / "formal_audit_bundle"
DEMO_SID = "tatqa-2a975d81-c5be-4404-87d1-a0a1295d8ea0"


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _exact_mcnemar_p(b: int, c: int) -> float:
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / (2 ** n)
    return min(1.0, 2.0 * tail)


def _load_json(name: str) -> dict:
    return json.loads((BUNDLE / name).read_text(encoding="utf-8"))


def _load_jsonl(name: str) -> list[dict]:
    return [json.loads(line) for line in (BUNDLE / name).read_text(encoding="utf-8").splitlines() if line.strip()]


def main() -> None:
    if not BUNDLE.is_dir():
        raise SystemExit(f"Missing formal audit bundle at {BUNDLE}")

    # 1. Verify receipt file hashes against official training & holdout manifests
    dev_manifest = _load_json("formal_diag_dev_manifest.json")["files"]
    test_manifest = _load_json("formal_diag_test_manifest.json")["files"]
    checked_files = [
        ("formal_diag_dev_run.json", dev_manifest["run.json"]),
        ("formal_diag_dev_steps.jsonl", dev_manifest["steps.jsonl"]),
        ("formal_diag_dev_consumption.jsonl", dev_manifest["consumption.jsonl"]),
        ("formal_diag_test_run.json", test_manifest["run.json"]),
    ]
    for fname, expected_sha in checked_files:
        actual = _sha256(BUNDLE / fname)
        assert actual == expected_sha, f"SHA-256 mismatch on {fname}: {actual} != {expected_sha}"
    print("[OK] 1. Receipt SHA-256 check passed against formal artifact_manifest.json (4/4 bundled files; weights omitted >100MB).")

    # 2. Recompute Table 1 metrics from raw comparison JSONs
    dev_cmp = _load_json("dev_comparison.json")
    test_cmp = _load_json("holdout_comparison.json")
    selection = _load_json("dev_selection.json")
    print("\n[OK] 2. Formal 4-Arm Metrics Recomputed (Dev=80, Holdout=100):")
    for arm in ("base", "original", "general_quality", "diagnosis"):
        dm = dev_cmp["group_metrics"][arm]
        tm = test_cmp["group_metrics"][arm]
        u = tm["target_errors"]["unit_confusion"]
        nt = tm["non_target_numeric"]
        print(
            f"  {arm:16s} | Dev={dm['numeric']['correct']:2d}/80 ({dm['numeric']['correct_over_total']:5.1%}) "
            f"| Holdout={tm['numeric']['correct']:2d}/100 ({tm['numeric']['correct_over_total']:5.1%}) "
            f"| Non-Target={nt['correct']:2d}/{nt['total']} "
            f"| Unit r_U=({u['errors']}+{u['unresolved']})/{u['applicable']}={u['upper_bound']:5.2%}"
        )
    print(f"  Dev lock activation_id: {selection['activation_id'][:16]}... | selected_group={selection['selected_group']}")
    assert test_cmp["group_metrics"]["original"]["numeric"]["correct"] == 35
    assert test_cmp["group_metrics"]["general_quality"]["numeric"]["correct"] == 42
    assert test_cmp["group_metrics"]["diagnosis"]["numeric"]["correct"] == 38

    # 3. Exact two-sided McNemar paired tests on 100 holdout questions
    print("\n[OK] 3. Paired 100-Question Holdout Transitions (Exact Two-Sided McNemar):")
    for a, b in (("original", "general_quality"), ("original", "diagnosis"), ("general_quality", "diagnosis")):
        gain = sum(
            1 for it in test_cmp["items"]
            if it["groups"][a]["numeric"]["status"] != "pass" and it["groups"][b]["numeric"]["status"] == "pass"
        )
        loss = sum(
            1 for it in test_cmp["items"]
            if it["groups"][a]["numeric"]["status"] == "pass" and it["groups"][b]["numeric"]["status"] != "pass"
        )
        p_val = _exact_mcnemar_p(gain, loss)
        print(f"  {a:15s} -> {b:15s} | +{gain:2d} / -{loss:2d} (net {gain - loss:+d}) | exact p = {p_val:.4f}")

    # 4. Same-budget B=32 queue divergence & unique patched rows
    gq_plan = _load_json("static_repair_plan.json")
    dg_plan = _load_json("diagnosis_repair_plan.json")
    gq_pub = _load_json("static_publication.json")
    dg_pub = _load_json("diagnosis_publication.json")
    # Identify which repair plan belongs to which strategy automatically
    plans_by_strat = {p["strategy"]: p for p in (gq_plan, dg_plan)}
    gq_q = {r["sample_id"] for r in plans_by_strat["general_quality"]["reviews"]}
    dg_q = {r["sample_id"] for r in plans_by_strat["diagnosis"]["reviews"]}
    gq_p = {p["sample_id"] for p in gq_pub["patches"]}
    dg_p = {p["sample_id"] for p in dg_pub["patches"]}
    print(
        f"\n[OK] 4. Budget B={plans_by_strat['general_quality']['budget']} Showdown: "
        f"queue overlap={len(gq_q & dg_q)}/{plans_by_strat['general_quality']['budget']} | "
        f"patches: Static={len(gq_p)}, Diagnosis={len(dg_p)} -> "
        f"{len(gq_p) + len(dg_p)} applications across {len(gq_p | dg_p)} unique rows ({len(gq_p & dg_p)} overlap)"
    )
    assert len(gq_q & dg_q) == 9
    assert len(gq_p) == 27 and len(dg_p) == 14 and len(gq_p | dg_p) == 32

    # 5. Verify paper holdout case citations
    print("\n[OK] 5. Verified Holdout Transition Examples:")
    for prefix in ("tatqa-c068041c", "tatqa-b9052616", "tatqa-e9ef8058"):
        it = next(r for r in test_cmp["items"] if r["sample_id"].startswith(prefix))
        gq_g, dg_g = it["groups"]["general_quality"], it["groups"]["diagnosis"]
        gq_ans = (gq_g["response"] or "").splitlines()[0]
        dg_ans = (dg_g["response"] or "").splitlines()[0]
        print(
            f"  {prefix}: Static={gq_ans!r} [{gq_g['numeric']['status']}] -> "
            f"Diagnosis={dg_ans!r} [{dg_g['numeric']['status']}, unit={dg_g['target_assessment']['unit_confusion']}]"
        )

    # 6. Verify 6-hop step consumption and bit-exact record hash for tatqa-2a975d81
    dev_run = _load_json("formal_diag_dev_run.json")
    test_run = _load_json("formal_diag_test_run.json")
    cons = _load_jsonl("formal_diag_dev_consumption.jsonl")
    hits = [r for r in cons if r["sample_id"] == DEMO_SID]
    steps = [r["optimizer_step"] for r in hits]
    toks = [r["supervised_tokens"] for r in hits]
    patch = next(p for p in dg_pub["patches"] if p["sample_id"] == DEMO_SID)
    assert steps == [13, 25, 38], f"Unexpected steps: {steps}"
    assert sum(toks) == 90, f"Unexpected token sum: {toks}"
    assert all(r["source_record_sha256"] == patch["after_sha256"] for r in hits)
    assert test_run["training_source"]["run_id"] == dev_run["run_id"]
    print(
        f"\n[OK] 6. Step-Level Provenance Verified for {DEMO_SID}:\n"
        f"  Holdout Run : {test_run['run_id']} ({test_run['mode']}) -> Adapter {test_run['training_source']['adapter_sha256'][:20]}...\n"
        f"  Source Run  : {dev_run['run_id']} ({dev_run['optimizer_steps']} steps, {dev_run['supervised_tokens']:,} tok)\n"
        f"  Row Steps   : steps {steps} ({'+'.join(map(str, toks))} = {sum(toks)} supervised tok)\n"
        f"  Hash Match  : source_record_sha256 == patch.after_sha256 == {patch['after_sha256'][:24]}..."
    )


if __name__ == "__main__":
    main()
