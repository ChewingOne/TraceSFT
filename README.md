# TraceSFT: Optimizer-Step Provenance and Budgeted Data Debugging for LLM Fine-Tuning

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB.svg)](https://www.python.org/)
[![DASFAA 2027 Demo](https://img.shields.io/badge/DASFAA%202027-Demo%20Track-2ea44f.svg)](https://dasfaa2027.github.io/)

**TraceSFT** is a local-first provenance, tamper-evident QLoRA audit, and budgeted human-in-the-loop (HITL) data debugging workbench for iterative supervised fine-tuning (SFT) of large language models, built over SQLite and content-addressed immutable snapshots.

---

## Demo Video (4 min, English Narrated)



https://github.com/user-attachments/assets/a8b16926-d8e7-4106-b424-d7d30398aa68





---

## Two Ways to Audit & Try TraceSFT (Zero GPU Required)

To keep this repository lightweight and transparent, we clearly separate our **formal paper verification bundle** from our **synthetic interactive tutorial**:

| Mode | Splits / Budget / Steps | Purpose & Scope | Command |
| :--- | :--- | :--- | :--- |
| **A. Formal TAT-QA Audit Bundle** (`formal_audit_bundle/`) | **256 / 80 / 100**, `B=32`, **48 real Qwen3-4B QLoRA steps** | Independently recomputes every cell of Table 1 directly from raw `items[]` and `posthoc_defect_audit_map.json` (`16/32/36/31` dev, `22/35/42/38` holdout, McNemar p-values, `27/52` & `14/52` recall, `0/16` & `5/16` year-col recall, `41/41` clean SHA-256 matches, 3 verification paths), verifies 4 receipt SHA-256s against `artifact_manifest.json`, and checks `tatqa-2a975d81` (`[13, 25, 38]`) & `tatqa-eb203d3e` (`[7, 17, 33]`). *(126 MB `.safetensors` weights omitted due to GitHub's 100 MB file limit.)* | `python scripts/verify_formal_results.py` |
| **B. Synthetic Offline Tutorial** (`scripts/build_demo_workspace.py`) | **8 / 4 / 4**, `B=4`, **6 synthetic steps** | Click through every TraceSFT UI tab live offline (zero GPU): 6-hop `sft trace`, 5-vector live tamper sandbox, `B=4` strategy divergence, 4-arm comparison, and offline mode-isolated evidence projector. *(Uses synthetic predictions and text placeholder adapters.)* | `python scripts/build_demo_workspace.py && bash scripts/launch_demo.sh` |

---

## Architecture Overview

![TraceSFT Architecture](assets/fig1_architecture.png)

TraceSFT answers a core operational data-management query in iterative SFT: *when evaluating a fine-tuned adapter on a holdout benchmark, which completed optimizer steps actually consumed a given patched training record?*

1. **Four Identifiers Informed by W3C PROV-DM & Step-Consumption Receipts:** Decouples *Experiment ID*, content-hashed idempotent *Job ID*, physical *Run ID*, and *Content SHA-256*. Separates **Exported** (7-file bundle), **Mask-Verified** (`preprocessing.jsonl`), and **Optimizer-Consumed** (`steps.jsonl`, `consumption.jsonl`) tiers. Trusting the pinned runner receipts and frozen configs, verification rejects semantic tampering (e.g., swapping Step-1 samples even under a forged `artifact_manifest.json`).
2. **Consumption-Constrained Budgeted Debugging & Exact Locking:** Ranking does not access injected defect labels over verified consumed rows $\mathcal{C}_{\text{consumed}}$, contrasting **Static Quality (`general_quality`)** vs. **Diagnosis-Guided (`diagnosis`)** under a shared review budget $B$ (inspected rows/arm). After selection, TraceSFT checks frozen training references via **three verification paths**: 40-digit decimal formula AST replay (`10` patches), year-column table arithmetic (`7` patches: `2` Static + `5` Diagnosis), or evidence-backed human review (`24` patches). Dev locking compares the three SFT arms (Base as reference) via exact Python `Fraction` arithmetic.
3. **Mode-Isolated Read-Only Advisor:** In the three restricted modes (`plan`, `diagnosis`, `repair`), the structured projector excludes all holdout-tagged (`split=model_test`) jobs and artifacts *before* truncation (retaining **29** structured items with **0** holdout-tagged entries in the formal workspace, or **26** items with **0** holdout-tagged entries in the 8/4/4 tutorial; protocol summaries retain holdout split ID/hash/count metadata, while `status` and `results` include holdout-tagged jobs/artifacts: `19/29` and `11/29` in the formal workspace). Offline attendees can inspect projected IDs and counts directly; live LLM querying is an optional online step.

---

## Zoomed Interactive Workbench Views

![TraceSFT UI Showcase](assets/fig2_ui_showcase.png)

---

## Quick Start

### 1. Independently Verify Formal TAT-QA Paper Results (~0.2s, Stdlib Only)

```bash
git clone https://github.com/ChewingOne/TraceSFT.git
cd TraceSFT
python3 scripts/verify_formal_results.py
```

### 2. Launch the Interactive Synthetic Offline Tutorial UI (~1s, Zero GPU)

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

python scripts/build_demo_workspace.py
bash scripts/launch_demo.sh
```

Open **`http://127.0.0.1:8501/?page=sft&lang=en`** to interact with all three demonstration scenarios:
- **Scenario 1 (`Lineage & Audit`):** Run 6-hop reverse optimizer-step lineage (`sft trace`) and inject live tamper attacks (e.g., *Swap Step-1 First 2 Samples + Forged Manifest*) in a read-only sandbox.
- **Scenario 2 (`Lineage & Audit` & `Model Comparison`):** Inspect same-budget queue divergence, 40-digit decimal AST replay proofs, and 4-arm paired transitions over frozen tables.
- **Scenario 3 (`Experiment Workflow` → `AI Assistant`):** Switch projection modes (`plan` / `diagnosis` / `repair` vs. `results`) **offline** to inspect exact projected evidence IDs and verify `0` holdout-tagged jobs/artifacts in the three restricted modes (`29` items in the formal workspace, `26` in the 8/4/4 tutorial), plus browse the immutable SQLite `Activity Log`.

---

## Formal Closed-Loop Case Study Highlights (Qwen3-4B QLoRA on TAT-QA)

Single-seed (`data_seed=17`) 4-arm controlled defect study on isolated **256 / 80 / 100** TAT-QA splits (`Qwen3-4B`, NF4 QLoRA, 48 optimizer steps, 256/256 rows consumed per SFT arm; 52 injected defects: 16 format noise, 20 unit confusions, 16 static-invisible year-column errors pre-screened for reference verifiability; manual reviews conducted by the author over frozen tables).

| Model Arm | Patches (Auto+Human) | Total Recall (/52) | Hidden Year-Col (/16) | Dev (80) | Holdout (100) | Unit $r_U$ (53) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Base (0 steps)** | — | — | — | 20.0% (16) | 22.0% (22) | 49.06% |
| **Original SFT (48 steps)** | 0 | 0.0% | 0.0% (0) | 40.0% (32) | 35.0% (35) | 5.66% |
| **Static Repair** ★ | **27** (11+16) | **51.92%** (27) | 0.00% (0) | **45.0%** (36) | **42.0%** (42) | 5.66% |
| **Diagnosis Repair** | 14 (6+8) | 26.92% (14) | **31.25%** (5) | 38.8% (31) | 38.0% (38) | **3.77%** |

- ★ All three SFT arms tied at `3/42` on dev unit $r_U$; Static won dev tie-break (`36/80`, `activation_id = 28bd89d6`) and stayed top on holdout (`42/100`), while Diagnosis moved ahead of Original (`38` vs. `35`).
- Under $B{=}32$ inspected rows/arm, Static (`27`) and Diagnosis (`14`) applied **41 patches across 32 unique training rows** (9 overlapping), all matching frozen references in this controlled study.
- On the 100 holdout questions, Static and Diagnosis answered `+7` and `+3` more questions correctly than Original SFT (two-sided exact McNemar $p{=}0.0654$ and $0.5488$; non-target correct `20/47` and `19/47` vs. Original `17/47`, with no drop observed). All three SFT arms share `1/53` confirmed unit errors; Diagnosis lowers $r_U$ from `5.66%` (`(1+2)/53`) to `3.77%` (`(1+1)/53`) by reducing unresolved unit outputs.
- Full breakdown, verified holdout cases (`c068041c`, `b9052616`, `e9ef8058`), and scope boundaries are documented in [`docs/FORMAL_RESULTS.md`](docs/FORMAL_RESULTS.md).

---

## Running the Test Suite & CLI

```bash
python -m unittest discover -s tests -v
```
*(In this public snapshot, 93 tests are collected: **91 pass**, and **2 skip** cleanly because legacy E6/E7 archival folders are excluded from Git.)*

CLI entry point:

```bash
python -m thesis_system --state-dir demo_workspace sft --help
```

Optional online 5-mode assistant evaluation (requires an official OpenAI-compatible API key):

```bash
export SFT_ASSISTANT_API_KEY="sk-..."
python scripts/rerun_official_assistant.py --state-dir demo_workspace
```

---

## Repository Structure

```text
TraceSFT/
├── formal_audit_bundle/           # 1.08 MB read-only formal TAT-QA verification JSON/JSONL receipts
├── scripts/
│   ├── verify_formal_results.py   # Independently recomputes Table 1, McNemar, B=32, & steps [13,25,38]
│   ├── build_demo_workspace.py    # 1-second zero-GPU builder for the 8/4/4 synthetic tutorial UI
│   ├── launch_demo.sh             # One-command English TraceSFT UI launcher
│   └── rerun_official_assistant.py # Optional online 5-mode assistant evaluator
├── thesis_system/                 # Core SQLite provenance store, QLoRA runner, verifier, repair & UI
├── tests/                         # 93 tests (91 pass, 2 skipped without legacy archives)
├── docs/
│   ├── FORMAL_RESULTS.md          # Complete formal 4-arm TAT-QA report, McNemar stats & boundaries
│   └── DEMO_VIDEO_SCRIPT.md       # Screencast walkthrough guide
├── assets/                        # Paper architecture and zoomed UI showcase figures
└── requirements*.txt              # Web, CUDA QLoRA, MLX, and figure dependencies
```

---

## Citation

```bibtex
@unpublished{zheng2026tracesft,
  author = {Zhiyong Zheng and Shunyang Liu and Zihao Guo},
  title  = {{TraceSFT}: Optimizer-Step Provenance and Budgeted Data Debugging for {LLM} Fine-Tuning},
  year   = {2026},
  note   = {Manuscript prepared for the {DASFAA} 2027 Demonstration Track},
  url    = {https://github.com/ChewingOne/TraceSFT}
}
```

For correspondence about the manuscript, contact Zihao Guo at [1991002470@stu.xjtu.edu.cn](mailto:1991002470@stu.xjtu.edu.cn).

## License

This project is released under the [MIT License](LICENSE).
