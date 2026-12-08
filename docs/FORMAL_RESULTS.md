# Formal Closed-Loop Empirical Study (Qwen3-4B QLoRA on TAT-QA)

This document summarizes the verified closed-loop 4-arm empirical evaluation reported in the TraceSFT DASFAA 2027 Demonstration Track paper.

## 1. Experimental Protocol & Hardware

- **Task & Benchmark**: Grounded financial table-and-text numeric QA on **TAT-QA** (`256` train / `80` dev `feedback` / `100` isolated holdout `model_test`), enforced by 5-way split isolation (table UID, sample/evidence IDs, normalized text, and 3-gram Jaccard $\ge 0.90$).
- **Controlled Blind Defect Injection**: `52` material-grounded training defects (`20.31%` of 256 rows):
  - `16` format noise defects
  - `20` unit-confusion defects (e.g., `million` vs. `%`)
  - `16` static-invisible year-column defects (syntactically valid numbers sourced from the wrong fiscal year column)
- **Model & QLoRA Configuration**: `Qwen3-4B` (NF4 double quantization, bf16 compute, deterministic seed `data_seed = 17`, `48` completed optimizer steps, `26,796` supervised tokens).
- **Compute Footprint**: Single consumer GPU (peak `7.63 / 9.45 GiB` VRAM); all `8` remote GPU jobs (4 dev + 4 holdout runs) completed in `51.2 min` with `720/720` valid predictions (`0` technical failures) and confirmed instance shutdowns.

## 2. Four-Arm Closed-Loop Results (`B = 32`, 12.5% Audit Budget)

| Model Arm | Patches (Auto + Human) | Total Defect Recall (/52) | Hidden Year-Col Recall (/16) | Dev Acc (80) | Holdout Acc (100) | Unit Confusion $r_U$ (53) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Base (0 steps) | — | — | — | 20.0% | 22.0% | 49.06% |
| Original SFT (48 steps) | 0 | 0.0% | 0.0% (0) | 40.0% | 35.0% | 5.66% |
| Static Repair (`general_quality`) ★ | **27** (11 + 16) | **51.9%** (27) | 0.0% (0) | **45.0%** | **42.0%** | 5.66% |
| Diagnosis Repair (`diagnosis`) | 14 (6 + 8) | 26.9% (14) | **31.3%** (5) | 38.8% | 38.0% | **3.77%** |

★ Locked on dev via exact `Fraction` model selection (`activation_id = 28bd89d6`), minimizing primary target upper bound $r_U = (E + U)/A$ under a $\le 0.05$ non-target accuracy drop guard.

## 3. Key Complementarity & Integrity Findings

- **100% Patch Precision**: All `41/41` applied patches across both strategies (`27` Static + `14` Diagnosis) had `0` false edits, verified via 40-digit deterministic decimal AST replay (`17` auto) and hash-checked human review (`24` human).
- **Queue Divergence**: Under identical budget `B = 32`, the Static and Diagnosis review queues overlapped on only `9/32` rows.
- **Strategy Complementarity**:
  - **Static Repair** densely eliminates syntactically overt noise and unit mismatches (`+7.0 pp` holdout over Original SFT, `42.0%`), but misses `0/16` hidden year-column errors.
  - **Diagnosis Repair** uniquely recovers `5/16 (31.3%)` static-invisible year-column errors via BM25 feedback attribution over actually consumed rows, attains the lowest holdout unit-confusion upper bound (`3.77%` vs. `5.66%`), and fixes divergent holdout cases such as `e9ef8058` (`-1.0` → `-1%`) and `c068041c` (`-0.7` → `-0.7 million`).
- **Verified Reverse Lineage Case**: `tatqa-2a975d81-c5be-4404-87d1-a0a1295d8ea0` (`48.61 million` → `48.61%`, 40-digit replay `(251.9 - 169.5) / 169.5 → 48.61356932...`), traced across 6 verified hops to optimizer steps `[13, 25, 38]` (`90` supervised tokens, `source_record_sha256 = 16d409e8...` matching `after_sha256` bit-for-bit).
- **System Integrity Verification**: `93` automated unit/integration/UI tests, `20`-round concurrent idempotency stress check, `7/7` tamper-evident control rejections (including swapped Step-1 samples under forged `artifact_manifest.json`), and `6/6` cloud fault-injection recovery checks.
- **Leakage-Free Assistant Verification**: Mode-aware projection pre-filters `model_test` before slicing, retaining `29` dev/repair items with `0` holdout leakage in `plan`/`diagnosis`/`repair` modes.

> **Note on LoRA Weights**: The six `126 MB` `adapter_model.safetensors` files (`~875 MB` total archive) exceed GitHub's `100 MB` per-file repository limit and are therefore omitted from Git history. Use `python scripts/build_demo_workspace.py` to generate a complete, cryptographically valid offline workspace locally in ~1 second for interactive UI exploration and live tamper verification.
