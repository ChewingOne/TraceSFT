# TraceSFT — 3.5-Minute English Screencast Script (DASFAA 2027 Demo Track)

> **Target Length**: 3 min 30 sec – 4 min 00 sec (within DASFAA's 10-minute screencast limit)  
> **Resolution**: 1920×1080 (or 1440×900 Retina) @ 30fps, clean browser window (hide bookmarks bar), zero notifications  
> **Pre-recording Launch**:
> ```bash
> python scripts/build_demo_workspace.py
> bash scripts/launch_demo.sh
> ```
> Open `http://127.0.0.1:8501/?page=sft&lang=en` (runs **100% offline, zero GPU required**).

---

## Scene 1: Opening & Motivation (0:00 – 0:35)

- **On Screen**: Show the **Experiment Workflow** tab of `TraceSFT` (6 green-checked stages, Workflow Jobs, Verified Artifacts, Audit Events). Slowly hover across the 6-stage stepper.
- **Voiceover / Subtitle**:
  > *"Welcome to TraceSFT, an auditable optimizer-step provenance and budgeted data debugging workbench for LLM supervised fine-tuning. In iterative SFT—such as adapting a 4B model to financial table-text QA on TAT-QA—existing trackers log run-level parameters, but cannot prove which training records actually updated model weights at each optimizer step, nor audit same-budget data cleaning across sessions. TraceSFT resolves this with a local-first SQLite provenance store, content-addressed immutable snapshots, and tamper-evident QLoRA execution receipts."*

## Scene 2: Scenario 1 — Reverse Optimizer-Step Lineage & Live Tamper Audit (0:35 – 1:40)

- **On Screen**:
  1. Click the **`Lineage & Audit`** tab.
  2. Scroll to **Reverse Optimizer-Step Lineage Tracer (Scenario 1)**. Keep `Diagnosis Repair` and a `[PATCHED]` sample selected.
  3. Point cursor down the 6-hop verified table (`1. Holdout Archive → 2. Adapter SHA-256 → 3. Source Training Run → 4. Child ← Parent Snapshot → 5. Optimizer Steps → 6. Source Record Hash`).
  4. Move right to **Live Tamper-Evident Audit Simulator (Scenario 1)**. Select **`Swap Step-1 First 2 Samples (+ Forged Manifest)`**, click **`Run Live Verification in Sandbox`**, pause 2 seconds on the red **`TAMPER DETECTED & REJECTED`** banner.
  5. Switch dropdown to **`Zero LoRA Weight Hash Delta (+ Forged Manifest)`** and click again to show a second semantic rejection.
- **Voiceover / Subtitle**:
  > *"In Scenario 1, we trace any holdout prediction backward through six cryptographically verified hops: from the `adapter_eval` archive and LoRA adapter SHA-256, back to the source training run, immutable child-to-parent snapshot lineage, and the exact optimizer steps where this patched training record contributed supervised tokens. Next, we launch a live tamper attack in a read-only sandbox: swapping the first two consumed samples in Step 1 and forging `artifact_manifest.json` to bypass byte checks. TraceSFT deterministically replays the seed-ordered step windows and immediately rejects the tampered archive."*

## Scene 3: Scenario 2 — Budgeted Data Debugging Showdown & Paired Transitions (1:40 – 2:50)

- **On Screen**:
  1. Scroll up to **Budgeted Data Debugging Showdown (Scenario 2)**: highlight the KPI cards (`Shared Budget B`, `Queue Overlap`, `Static Repair Patches`, `Diagnosis Repair Patches`).
  2. Show the before/after patch card for `tatqa-2a975d81`: `Final answer: 48.61 million` → `Final answer: 48.61%`, plus the green **`40-Digit Deterministic Arithmetic Replay Verified`** banner.
  3. Switch to the **`Model Comparison`** tab (`Holdout (model_test)` loaded automatically). Show the 4-arm metrics table, same-budget repair provenance table, and paired transition chips.
  4. Select a `[DIFF]` divergent question and expand `Static Repair` vs. `Diagnosis Repair` side-by-side outputs over the frozen financial table.
- **Voiceover / Subtitle**:
  > *"In Scenario 2, we compare two prioritization policies over the identical optimizer-consumed pool and fixed audit budget. Every auto-patch is verified from the record's own financial table via a 40-digit decimal AST evaluator—here correcting `48.61 million` to `48.61%`—while ambiguous cases route to hash-checked human review, achieving 100% patch precision. In the Model Comparison view, both repaired arms substantially outperform noisy Original SFT on the isolated holdout split while exposing clear complementarity between Static Repair and Diagnosis-Guided Repair."*

## Scene 4: Scenario 3 — Leakage-Free Assistant & Wrap-Up (2:50 – 3:35)

- **On Screen**:
  1. Return to **`Experiment Workflow`** → click **`AI Assistant`** tab.
  2. Show the mode selector (`Plan`, `Diagnose Errors`, `Review Repairs`, `Analyze Results`) highlighting holdout isolation (`0 model_test` leakage in non-results modes), then briefly show the **`Activity Log`** tab with immutable SQLite lifecycle events.
- **Voiceover / Subtitle**:
  > *"Finally, Scenario 3 demonstrates our read-only evidence-grounded assistant. Its mode-aware projector strips all `model_test` holdout jobs and artifacts before truncation in planning, diagnosis, and repair modes—guaranteeing zero holdout leakage while binding every finding to verified artifact IDs. All operations are recorded in an immutable SQLite audit trail. Thank you for watching TraceSFT; our code and offline demo are publicly available at github.com/ChewingOne/TraceSFT."*
