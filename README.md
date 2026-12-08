# TraceSFT: Optimizer-Step Provenance and Budgeted Data Debugging for LLM Fine-Tuning

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB.svg)](https://www.python.org/)
[![DASFAA 2027 Demo](https://img.shields.io/badge/DASFAA%202027-Demo%20Track-2ea44f.svg)](https://dasfaa2027.github.io/)

**TraceSFT** is a local-first provenance, tamper-evident QLoRA audit, and budgeted human-in-the-loop (HITL) data debugging workbench for iterative supervised fine-tuning (SFT) of large language models, built over SQLite and content-addressed immutable snapshots.

---

## Demo Video 

https://github.com/user-attachments/assets/9352f2b5-3350-4cd8-a9a7-3b8958e30048



## Architecture Overview

![TraceSFT Architecture](assets/fig1_architecture.png)

TraceSFT addresses three core data-management gaps in iterative LLM SFT:

1. **Optimizer-Step Provenance (W3C PROV-DM 4-Level Identity):** Decouples *Experiment ID*, content-hashed idempotent *Job ID*, physical *Run ID*, and *Content SHA-256*. Separates **Exported** (7-file bundle), **Mask-Verified** (`preprocessing.jsonl`), and **Optimizer-Consumed** (`steps.jsonl`, `consumption.jsonl`) tiers, catching byte-level and semantic tampering (e.g., swapping Step-1 samples even with a forged manifest).
2. **Consumption-Constrained Budgeted Data Debugging:** Under a shared review budget $B$ over the verified consumed training pool, compares **Static Quality (`general_quality`)** vs. **Diagnosis-Guided (`diagnosis`)** prioritization with 40-digit deterministic decimal AST replay, hash-checked human review, atomic child snapshot publication, and exact Python `Fraction` model locking on dev before touching holdout.
3. **Read-Only Leakage-Free Assistant:** Supports 5 advisory modes (`plan`, `status`, `diagnosis`, `repair`, `results`) over OpenAI-compatible APIs while pre-filtering all `model_test` holdout jobs and artifacts *before* context truncation in non-results modes (**0 holdout leakage**).

---

## Interactive Workbench Showcase

![TraceSFT UI Showcase](assets/fig2_ui_showcase.png)

---

## Quick Start (100% Offline, Zero GPU Required)

Clone the repository, install Streamlit, build a cryptographically verified offline demo workspace in ~1 second, and launch the English **TraceSFT** workbench:

```bash
git clone https://github.com/ChewingOne/TraceSFT.git
cd TraceSFT

python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# 1. Build a self-contained, cryptographically verified 4-arm demo workspace (~1s, CPU-only)
python scripts/build_demo_workspace.py

# 2. Launch the English TraceSFT interactive workbench
bash scripts/launch_demo.sh
```

Then open **`http://127.0.0.1:8501/?page=sft&lang=en`** in your browser to try all three demonstration scenarios interactively:
- **Scenario 1 (`Lineage & Audit`):** Run 6-hop reverse optimizer-step lineage (`sft trace`) from holdout predictions back to exact optimizer steps and record hashes, then inject live tamper attacks (e.g., *Swap Step-1 First 2 Samples + Forged Manifest*) in a read-only sandbox.
- **Scenario 2 (`Lineage & Audit` & `Model Comparison`):** Inspect same-budget queue divergence between `Static Repair` and `Diagnosis Repair`, inspect 40-digit decimal AST replay proofs, and browse per-question 4-arm paired transitions over frozen financial tables.
- **Scenario 3 (`Experiment Workflow` → `AI Assistant`):** Probe `diagnosis`/`repair` modes to verify zero `model_test` holdout leakage, and inspect the immutable SQLite `Activity Log`.

---

## Empirical Highlights (Formal 4-Arm Qwen3-4B Study on TAT-QA)

We evaluated TraceSFT end-to-end on isolated **256 / 80 / 100** TAT-QA splits with **Qwen3-4B** (NF4 QLoRA, 48 optimizer steps, peak 7.63/9.45 GiB VRAM, 8 GPU jobs completed in 51.2 min, 720/720 predictions with 0 failures), injecting **52 blind material-grounded defects (20.31%)**: 16 format noise, 20 unit confusions, and 16 static-invisible year-column errors.

| Model Arm | Patches (Auto+Human) | Total Recall (/52) | Hidden Year-Col (/16) | Dev Acc (80) | Holdout Acc (100) | Unit Confusion $r_U$ (53) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Base (0 steps)** | — | — | — | 20.0% | 22.0% | 49.06% |
| **Original SFT (48 steps)** | 0 | 0.0% | 0.0% (0) | 40.0% | 35.0% | 5.66% |
| **Static Repair** ★ | **27** (11+16) | **51.9%** (27) | 0.0% (0) | **45.0%** | **42.0%** | 5.66% |
| **Diagnosis Repair** | 14 (6+8) | 26.9% (14) | **31.3%** (5) | 38.8% | 38.0% | **3.77%** |

- ★ Locked on dev via exact `Fraction` selection (`activation_id = 28bd89d6`). All **41/41** applied patches achieved **100% precision** (0 false edits).
- Full experimental breakdown and verification logs are documented in [`docs/FORMAL_RESULTS.md`](docs/FORMAL_RESULTS.md).

---

## Running the Test Suite & CLI

Run the full unit and integration test suite (including provenance isolation, 6-layer verification, tamper-control suites, leakage-free assistant projection, and Streamlit `AppTest` UI checks):

```bash
python -m unittest discover -s tests -v
```

CLI entry point (inspect frozen protocols, trace holdout archives, verify bundles, or launch the worker):

```bash
python -m thesis_system --state-dir demo_workspace sft --help
```

Optional: to exercise the read-only 5-mode AI Assistant against an official OpenAI-compatible endpoint (e.g., DeepSeek or OpenAI):

```bash
export SFT_ASSISTANT_API_KEY="sk-..."
# Optional custom endpoint/model (defaults to https://api.deepseek.com / deepseek-chat):
# export SFT_ASSISTANT_BASE_URL="https://api.openai.com"
# export SFT_ASSISTANT_MODEL="gpt-4o-mini"
python scripts/rerun_official_assistant.py --state-dir demo_workspace
```

---

## Repository Structure

```text
TraceSFT/
├── thesis_system/             # Core provenance store, QLoRA runner, verifier, repair engine & Streamlit UI
│   ├── sft/                   # Data freezing, BM25 diagnosis, 40-digit repair, locking, tracing, assistant
│   ├── engine/                # Scorer, 4-arm comparison, exact numeric evaluator
│   └── workbench/             # Bilingual (EN/ZH) TraceSFT Streamlit UI (Workflow, Protocol, Lineage & Audit, Comparison)
├── tests/                     # 93 unit, integration, tamper-control, and Streamlit AppTest checks
├── scripts/
│   ├── build_demo_workspace.py    # 1-second zero-GPU builder for a cryptographically verified offline workspace
│   ├── launch_demo.sh             # One-command English UI launcher
│   └── rerun_official_assistant.py # Official OpenAI-compatible 5-mode assistant evaluator
├── docs/
│   ├── FORMAL_RESULTS.md          # Complete formal 4-arm Qwen3-4B TAT-QA empirical report
│   └── DEMO_VIDEO_SCRIPT.md       # 3.5-minute English screencast script
├── assets/                    # Paper architecture and UI showcase figures
└── requirements*.txt          # Web, CUDA QLoRA, MLX, and figure dependencies
```

---

## Citation

If you find TraceSFT useful in your research or engineering workflows, please cite our DASFAA 2027 Demonstration Track paper:

```bibtex
@inproceedings{tracesft2027dasfaa,
  title     = {TraceSFT: Optimizer-Step Provenance and Budgeted Data Debugging for LLM Fine-Tuning},
  booktitle = {Proceedings of the 32nd International Conference on Database Systems for Advanced Applications (DASFAA 2027), Demonstration Track},
  year      = {2027},
  publisher = {Springer LNCS}
}
```

## License

This project is released under the [MIT License](LICENSE).
