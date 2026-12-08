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
| Diagnosis Repair (`diagnosis`) | 14 (6 + 8) | 26.92% (14) | **31.25%** (5) | 38.8% (31) | 38.0% (38) | 19/47 | **`(1+1)/53 = 3.77%`** |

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
- **Complementarity**: Static densely repairs explicit noise (`42/100` holdout) yet **recovers `0/16` (`0.00%`)** hidden year-column defects; Diagnosis uniquely recovers **`5/16 (31.25%)`** hidden year-column defects and lowers holdout unit $r_U$ from `5.66%` (`(1+2)/53`) to `3.77%` (`(1+1)/53`) by reducing unresolved unit outputs (all three SFT arms share `1/53` confirmed unit errors).
- **Verified Holdout Cases**:
  - `tatqa-c068041c`: Static `-0.7` (`unresolved`) → Diagnosis `-0.7 million` (`pass`, gold `-0.7 million`).
  - `tatqa-b9052616`: Static `0 million` (`fail`) → Diagnosis `-6 million` (`pass`, gold `-6 million`).
  - `tatqa-e9ef8058` *(unit-determinability vs. full accuracy illustration)*: Static `-1.0` (`unresolved`) → Diagnosis `-1%` (clears `unit_confusion` to `clear`, while numeric verdict remains `fail` because gold is `+1%`).
- **Three Patch Verification Paths**: Across `41` patch applications (`27` Static + `14` Diagnosis, covering `32` unique rows with `9` overlapping), TraceSFT applied:
  - `10` **40-digit decimal formula AST replays** (`9` Static + `1` Diagnosis);
  - `7` **year-column table arithmetic checks** (`2` Static monetary unit rows + `5` Diagnosis hidden year-column rows — note that `year_column_arithmetic` is the verification method, while Static recovered `0/16` injected year-column defects);
  - `24` **evidence-backed author human reviews** (`16` Static + `8` Diagnosis).
  All `41/41` applied patches match `clean_record_sha256` in `posthoc_defect_audit_map.json` bit-for-bit (`0` false edits).
- **Verified Reverse Step-Consumption Cases**:
  - `tatqa-2a975d81-c5be-4404-87d1-a0a1295d8ea0` (gross-profit growth `48.61 million` → `48.61%`, formula AST replay `(251.9 - 169.5) / 169.5 → 48.61356932...`), traced to optimizer steps `[13, 25, 38]` (`30 + 30 + 30 = 90` supervised tokens) with `source_record_sha256 = 16d409e8...` matching `after_sha256`.
  - `tatqa-eb203d3e-1930-4e46-807d-bcc79f4a109a` (hidden year-column defect `81.8 million` → `45.3 million`, directly nominated by a dev year-column error and verified via `year_column_arithmetic`), traced to steps `[7, 17, 33]` (`29 + 29 + 29 = 87` supervised tokens) with `source_record_sha256 = 36bf0b76...` matching `after_sha256`.
- **Offline Evidence Projector**: In the three restricted modes (`plan`, `diagnosis`, `repair`), the structured projector excludes all holdout-tagged (`split=model_test`) jobs and artifacts before truncation (**29** items with **0** holdout-tagged entries in the formal workspace; **26** items with **0** holdout-tagged entries in the 8/4/4 tutorial). Protocol metadata still retains holdout split ID/hash/size, while `status` (`19/29`) and `results` (`11/29`) intentionally expose holdout-tagged execution/comparison entries. Live LLM querying is optional online.
