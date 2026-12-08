# Formal Controlled Closed-Loop Case Study (Qwen3-4B QLoRA on TAT-QA)

This document summarizes the verified closed-loop 4-arm empirical evaluation reported in the TraceSFT DASFAA 2027 Demonstration Track paper. Every metric and step receipt below can be independently recomputed from `formal_audit_bundle/` via:

```bash
python3 scripts/verify_formal_results.py
```

## 1. Protocol, Injection Design, and Scope Boundaries

- **Task & Benchmark**: Grounded financial table-and-text numeric QA on **TAT-QA** (`256` train / `80` dev `feedback` / `100` isolated holdout `model_test`), enforced by 5-way split isolation (table UID, sample/evidence IDs, normalized text, and 3-gram Jaccard $\ge 0.90$).
- **Controlled Defect Injection (`52` defects, `20.31%`)**:
  - `16` format noise defects
  - `20` unit-confusion defects (e.g., `million` vs. `%`)
  - `16` static-invisible year-column defects (syntactically valid numbers sourced from an adjacent fiscal year column)
  - *Methodological boundary*: The `36` unit-confusion and year-column candidates were pre-screened using the reference verifier so that every injected defect was deterministically verifiable against frozen references. Ranking under budget $B{=}32$ is **blind** to the injected defect table; only once a candidate enters review does verification read frozen formulas/references or route to author-conducted manual review against the original frozen financial table. This evaluates same-budget prioritization under controlled conditions rather than unconstrained production auto-correction precision.
- **Model & Seed**: `Qwen3-4B` (NF4 double quantization, bf16 compute, single deterministic seed `data_seed = 17`, `48` completed optimizer steps, `26,796` supervised tokens). All three SFT arms consumed `256/256` training rows; exclusion of filtered/unconsumed rows from $\mathcal{C}_{\text{consumed}}$ is separately verified by automated unit tests (`test_diagnose_and_repair_only_actually_consumed_rows`).

## 2. Four-Arm Closed-Loop Results (`B = 32` Inspected Rows/Arm)

| Model Arm | Patches (Auto + Human) | Defect Recall (/52) | Year-Col (/16) | Dev (80) | Holdout (100) | Non-Target (47) | Unit $r_U = (E{+}U)/53$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Base (0 steps) | — | — | — | 20.0% (16) | 22.0% (22) | 13/47 | `(1+25)/53 = 49.06%` |
| Original SFT (48 steps) | 0 | 0.0% | 0.0% (0) | 40.0% (32) | 35.0% (35) | 17/47 | `(1+2)/53 = 5.66%` |
| Static Repair (`general_quality`) ★ | **27** (11 + 16) | **51.9%** (27) | 0.0% (0) | **45.0%** (36) | **42.0%** (42) | 20/47 | `(1+2)/53 = 5.66%` |
| Diagnosis Repair (`diagnosis`) | 14 (6 + 8) | 26.9% (14) | **31.3%** (5) | 38.8% (31) | 38.0% (38) | 19/47 | **`(1+1)/53 = 3.77%`** |

★ Dev locking compares the three SFT arms (Base as reference). All three SFT arms tied at `3/42` on dev unit $r_U$; Static won the dev accuracy tie-break (`36/80`, `activation_id = 28bd89d6`) and stayed first on holdout (`42/100`), while Diagnosis moved ahead of Original on holdout (`38` vs. `35`).

## 3. Paired 100-Question Holdout Transitions (Exact Two-Sided McNemar)

Conditioned on this single-seed training run (not capturing cross-seed variance), counting `pass` as correct and `fail`/`unresolved` as incorrect:

| Holdout Pair (A → B) | A Wrong → B Correct | A Correct → B Wrong | Net Delta | Exact Two-Sided McNemar $p$ |
| :--- | :---: | :---: | :---: | :---: |
| Original → Static | 9 | 2 | +7 | `0.0654` |
| Original → Diagnosis | 7 | 4 | +3 | `0.5488` |
| Static → Diagnosis | 5 | 9 | -4 | `0.4240` |

## 4. Budgeted Debugging, Verified Cases, and Provenance Boundaries

- **Budget & Unique Rows**: Under `B = 32` inspected candidate rows per arm, queue overlap was `9/32`. Across both arms, **41 patch applications** (`27` Static + `14` Diagnosis) covered **32 unique training rows** (`9` patched by both), all matching frozen references in this controlled study (`0` false edits).
- **Complementarity**: Static densely repairs explicit noise (`42/100` holdout) yet **recovers `0/16`** hidden year-column defects; Diagnosis uniquely recovers **`5/16 (31.3%)`** hidden year-column defects and lowers holdout unit $r_U$ from `5.66%` (`(1+2)/53`) to `3.77%` (`(1+1)/53`) by reducing unresolved unit outputs (all three SFT arms share `1/53` confirmed unit errors).
- **Verified Holdout Cases**:
  - `tatqa-c068041c`: Static `-0.7` (`unresolved`) → Diagnosis `-0.7 million` (`pass`, gold `-0.7 million`).
  - `tatqa-b9052616`: Static `0 million` (`fail`) → Diagnosis `-6 million` (`pass`, gold `-6 million`).
  - `tatqa-e9ef8058` *(unit-determinability vs. full accuracy illustration)*: Static `-1.0` (`unresolved`) → Diagnosis `-1%` (clears `unit_confusion` to `clear`, while numeric verdict remains `fail` because gold is `+1%`).
- **Verified Reverse Step-Consumption Case**: `tatqa-2a975d81-c5be-4404-87d1-a0a1295d8ea0` (`48.61 million` → `48.61%`, 40-digit replay `(251.9 - 169.5) / 169.5 → 48.61356932...`), traced across 6 verified hops to optimizer steps `[13, 25, 38]` (`30 + 30 + 30 = 90` supervised tokens) with `source_record_sha256 = 16d409e8...` matching `after_sha256` bit-for-bit.
- **Verification Scope**: `formal_audit_bundle/` verifies SHA-256 integrity of `run.json`, `steps.jsonl`, and `consumption.jsonl` against `artifact_manifest.json`. Because the six `126 MB` `adapter_model.safetensors` files (`~875 MB` total) exceed GitHub's `100 MB` file limit, full byte-level adapter verification requires the complete local weight archive.
- **Automated Checks**: `93` tests collected in the public snapshot (`91` pass, `2` skipped cleanly when legacy E6/E7 research archives are absent), `20`-round concurrent idempotency checks, and `7/7` tamper-evident controls.
- **Offline Evidence Projector**: In `plan`, `diagnosis`, and `repair` modes, the structured evidence projector strips all `model_test` entries before truncation (`29` dev/repair/protocol/event items, `0` `model_test` entries in the formal workspace). Live LLM querying is optional online.
