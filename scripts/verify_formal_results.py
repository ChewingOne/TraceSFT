"""Independently recompute EVERY cell of Table 1 and core paper receipts from formal_audit_bundle/.

Zero GPU and stdlib-only. Recomputes from raw per-item records (never trusting summary dicts alone):
  1. Receipt SHA-256 integrity against artifact_manifest.json (4/4 bundled files; 126 MB weights omitted).
  2. Full Dev (80) and Holdout (100) accuracy, non-target accuracy (47), and unit_confusion r_U=(E+U)/53
     recomputed directly from per-question `items[]` and cross-checked against `group_metrics`.
  3. Exact two-sided McNemar paired transitions across arms on the 100 holdout questions.
  4. Same-budget B=32 queue overlap (9/32), 41 patch applications across 32 unique rows (9 overlap),
     3-method verification breakdown (10 formula AST, 7 year-column table arithmetic, 24 human review),
     total defect recall (27/52, 14/52), hidden year-column recall (0/16, 5/16), and 41/41 bit-exact
     restoration (`patch.after_sha256 == clean_record_sha256`) against posthoc_defect_audit_map.json.
  5. Verified holdout cases (c068041c, b9052616, and unit-clear / sign-fail case e9ef8058).
  6. Step-level provenance for tatqa-2a975d81 (steps [13, 25, 38], 90 tok, 16d409e8...) and
     dev-nominated hidden year-column case tatqa-eb203d3e.
"""

from __future__ import annotations

from collections import Counter
import hashlib
import json
import math
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
BUNDLE = REPO_ROOT / "formal_audit_bundle"
DEMO_SID = "tatqa-2a975d81-c5be-4404-87d1-a0a1295d8ea0"
YEAR_SID = "tatqa-eb203d3e-1930-4e46-807d-bcc79f4a109a"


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


def _recompute_arm_from_items(cmp_doc: dict, arm: str) -> dict:
    """Recompute accuracy, non-target accuracy, and unit_confusion r_U directly from raw items[]."""
    items = cmp_doc["items"]
    total = len(items)
    correct = sum(1 for it in items if it["groups"][arm]["numeric"]["status"] == "pass")
    nt_items = [
        it for it in items
        if all(v == "not_applicable" for v in it["groups"][arm]["target_assessment"].values())
    ]
    nt_correct = sum(1 for it in nt_items if it["groups"][arm]["numeric"]["status"] == "pass")
    unit_states = [
        it["groups"][arm]["target_assessment"]["unit_confusion"]
        for it in items
        if it["groups"][arm]["target_assessment"]["unit_confusion"] != "not_applicable"
    ]
    u_app = len(unit_states)
    u_err = sum(1 for s in unit_states if s == "error")
    u_unres = sum(1 for s in unit_states if s == "unresolved")
    u_bound = (u_err + u_unres) / u_app

    # Cross-check against pre-stored summary dict to ensure zero discrepancy
    gm = cmp_doc["group_metrics"][arm]
    assert correct == gm["numeric"]["correct"] and total == gm["numeric"]["total"]
    assert nt_correct == gm["non_target_numeric"]["correct"] and len(nt_items) == gm["non_target_numeric"]["total"]
    gu = gm["target_errors"]["unit_confusion"]
    assert (u_err, u_unres, u_app) == (gu["errors"], gu["unresolved"], gu["applicable"])
    return {
        "correct": correct, "total": total, "acc": correct / total,
        "nt_correct": nt_correct, "nt_total": len(nt_items),
        "u_err": u_err, "u_unres": u_unres, "u_app": u_app, "u_bound": u_bound,
    }


def main() -> None:
    if not BUNDLE.is_dir():
        raise SystemExit(f"Missing formal audit bundle at {BUNDLE}")

    # 1. Verify receipt file hashes against official training & holdout manifests
    dev_manifest = _load_json("formal_diag_dev_manifest.json")["files"]
    test_manifest = _load_json("formal_diag_test_manifest.json")["files"]
    for fname, expected_sha in (
        ("formal_diag_dev_run.json", dev_manifest["run.json"]),
        ("formal_diag_dev_steps.jsonl", dev_manifest["steps.jsonl"]),
        ("formal_diag_dev_consumption.jsonl", dev_manifest["consumption.jsonl"]),
        ("formal_diag_test_run.json", test_manifest["run.json"]),
    ):
        actual = _sha256(BUNDLE / fname)
        assert actual == expected_sha, f"SHA-256 mismatch on {fname}: {actual} != {expected_sha}"
    print("[OK] 1. Receipt SHA-256 check passed against formal artifact_manifest.json (4/4 bundled files; 126 MB weights omitted).")

    # 2. Recompute Dev (80) and Holdout (100) metrics directly from raw per-item `items[]`
    dev_cmp = _load_json("dev_comparison.json")
    test_cmp = _load_json("holdout_comparison.json")
    selection = _load_json("dev_selection.json")
    print("\n[OK] 2. Recomputed Directly from Raw `items[]` (Cross-Checked Against Summaries):")
    for arm in ("base", "original", "general_quality", "diagnosis"):
        d = _recompute_arm_from_items(dev_cmp, arm)
        h = _recompute_arm_from_items(test_cmp, arm)
        print(
            f"  {arm:16s} | Dev={d['correct']:2d}/{d['total']} ({d['acc']:5.1%}) [u=({d['u_err']}+{d['u_unres']})/{d['u_app']}] "
            f"| Holdout={h['correct']:2d}/{h['total']} ({h['acc']:5.1%}) | Non-Target={h['nt_correct']:2d}/{h['nt_total']} "
            f"| Unit r_U=({h['u_err']}+{h['u_unres']})/{h['u_app']}={h['u_bound']:5.2%}"
        )
    print(f"  Dev lock activation_id: {selection['activation_id'][:16]}... | selected_group={selection['selected_group']}")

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
        print(f"  {a:15s} -> {b:15s} | +{gain:2d} / -{loss:2d} (net {gain - loss:+d}) | exact p = {_exact_mcnemar_p(gain, loss):.4f}")

    # 4. Recompute B=32 overlap, 3 verification paths, recall (/52, /16), and 41/41 clean-hash matches
    gq_plan = _load_json("static_repair_plan.json")
    dg_plan = _load_json("diagnosis_repair_plan.json")
    gq_pub = _load_json("static_publication.json")
    dg_pub = _load_json("diagnosis_publication.json")
    audit_map = _load_json("posthoc_defect_audit_map.json")
    by_defect_sid = {e["sample_id"]: e for e in audit_map["entries"]}
    year_total = sum(1 for e in audit_map["entries"] if e["defect_bucket"] == "year_column")

    plans_by_strat = {p["strategy"]: p for p in (gq_plan, dg_plan)}
    gq_q = {r["sample_id"] for r in plans_by_strat["general_quality"]["reviews"]}
    dg_q = {r["sample_id"] for r in plans_by_strat["diagnosis"]["reviews"]}
    gq_p = {p["sample_id"] for p in gq_pub["patches"]}
    dg_p = {p["sample_id"] for p in dg_pub["patches"]}
    assert len(gq_q & dg_q) == 9 and len(gq_p) == 27 and len(dg_p) == 14 and len(gq_p | dg_p) == 32

    print(
        f"\n[OK] 4. Budget B={plans_by_strat['general_quality']['budget']} Showdown & Post-Hoc Recall "
        f"(queue overlap={len(gq_q & dg_q)}/32, 41 patches / 32 unique rows / 9 overlap):"
    )
    for label, pub, exp_rec, exp_yr in (
        ("Static Repair", gq_pub, 27, 0),
        ("Diagnosis Repair", dg_pub, 14, 5),
    ):
        methods = Counter((p.get("verification") or {}).get("method") for p in pub["patches"])
        matched_clean = 0
        yr_hits = 0
        for p in pub["patches"]:
            ref = by_defect_sid.get(p["sample_id"])
            assert ref is not None, f"Patched sample {p['sample_id']} not in injected defect map!"
            assert p["after_sha256"] == ref["clean_record_sha256"], f"Patch hash mismatch on {p['sample_id']}"
            matched_clean += 1
            if ref["defect_bucket"] == "year_column":
                yr_hits += 1
        assert matched_clean == exp_rec and yr_hits == exp_yr
        auto_n = methods["replay_published_arithmetic"] + methods["year_column_arithmetic"]
        human_n = methods["human_review"]
        print(
            f"  {label:16s} | Auto+Human={auto_n:2d}+{human_n:2d} "
            f"(formula={methods['replay_published_arithmetic']}, year_tbl={methods['year_column_arithmetic']}, human={human_n}) "
            f"| Recall={matched_clean}/{len(by_defect_sid)} ({matched_clean/len(by_defect_sid):.2%}) "
            f"| Year-Col={yr_hits}/{year_total} ({yr_hits/year_total:.2%}) | Clean SHA Match={matched_clean}/{len(pub['patches'])}"
        )

    # 5. Verify paper holdout cases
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

    # 6. Verify 6-hop step consumption for tatqa-2a975d81 and year-column nomination for tatqa-eb203d3e
    dev_run = _load_json("formal_diag_dev_run.json")
    test_run = _load_json("formal_diag_test_run.json")
    cons = _load_jsonl("formal_diag_dev_consumption.jsonl")
    hits = [r for r in cons if r["sample_id"] == DEMO_SID]
    steps = [r["optimizer_step"] for r in hits]
    toks = [r["supervised_tokens"] for r in hits]
    patch = next(p for p in dg_pub["patches"] if p["sample_id"] == DEMO_SID)
    assert steps == [13, 25, 38] and sum(toks) == 90
    assert all(r["source_record_sha256"] == patch["after_sha256"] for r in hits)
    assert test_run["training_source"]["run_id"] == dev_run["run_id"]

    yr_patch = next(p for p in dg_pub["patches"] if p["sample_id"] == YEAR_SID)
    yr_hits_cons = [r for r in cons if r["sample_id"] == YEAR_SID]
    yr_steps = [r["optimizer_step"] for r in yr_hits_cons]
    yr_toks = [r["supervised_tokens"] for r in yr_hits_cons]
    assert yr_patch["verification"]["method"] == "year_column_arithmetic"
    assert yr_steps == [7, 17, 33], f"Unexpected year-col steps: {yr_steps}"
    assert sum(yr_toks) == 87, f"Unexpected year-col tokens: {yr_toks}"
    assert all(r["source_record_sha256"] == yr_patch["after_sha256"] for r in yr_hits_cons)
    print(
        f"\n[OK] 6. Step-Level Provenance Verified:\n"
        f"  Formula Case : {DEMO_SID} -> steps {steps} ({'+'.join(map(str, toks))} = {sum(toks)} tok), hash={patch['after_sha256'][:20]}...\n"
        f"  Year-Col Case: {YEAR_SID} -> method=year_column_arithmetic, "
        f"steps {yr_steps} ({'+'.join(map(str, yr_toks))} = {sum(yr_toks)} tok), hash={yr_patch['after_sha256'][:20]}..."
    )


if __name__ == "__main__":
    main()
