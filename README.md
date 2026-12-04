# greenhouse-multimodal-automation

**Episode-Shortcut Auditing and Fault-Tolerant Multimodal Fusion for Smart-Greenhouse Crop Disease Diagnosis**

[![Tests](https://github.com/thinkiamparanoid2/greenhouse-multimodal-bench/actions/workflows/tests.yml/badge.svg)](https://github.com/thinkiamparanoid2/greenhouse-multimodal-bench/actions/workflows/tests.yml)
[![Paper PDF](https://img.shields.io/badge/Paper-PDF-b31b1b)](paper/main.pdf)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

This repository provides a **three-tier shortcut & data-leakage benchmark** and a **21-scenario hardware fault-tolerance study** on the official ground-truth **LG AI Research / DACON Crop Disease Diagnosis** dataset (`5,767` human-labeled leaf RGB images paired with 48-hour greenhouse microclimate logs across 6 crops and 25 `crop_disease_stage` classes).

- **Full Manuscript (LaTeX + Compiled PDF):** [`paper/main.pdf`](paper/main.pdf) ([`paper/main.tex`](paper/main.tex))
- **5-Minute Plain-English Study & Recall Guide:** [`docs/QUICK_STUDY_GUIDE.md`](docs/QUICK_STUDY_GUIDE.md)
- **Technical Architecture & Protocol Spec:** [`docs/ARCHITECTURE_AND_PROTOCOL.md`](docs/ARCHITECTURE_AND_PROTOCOL.md)

---

## Core Empirical Findings

### 1. Two-Level Greenhouse Shortcut Audit (`Random` vs `Session-Disjoint` vs `Episode-Disjoint`)
Auditing all `5,767` raw image–CSV pairs revealed `764` dual-logger timestamp collisions, `785` unique CSV session hashes, and — via graph connected components over shared `(timestamp, Temp, RH, DewPoint)` tuples — **only 98 independent physical greenhouse episodes**:

- **Tier 0 (`Random Split`, 19 classes):** `95.7%` of test instances share an exact byte-for-byte CSV log with training; a **zero-learning SHA-1 hash lookup scores 90.85% test accuracy** (vs. `94.4%` static IoT MLP).
- **Tier 1 (`Session-Disjoint`, 0% shared CSVs):** Multimodal `FiLM` fusion (**`92.2%`** acc / **`0.801`** Macro-F1) outperforms Camera-only `MobileNetV3-Large` (**`89.7%`** / **`0.731`** F1) by **`+7.0%` Macro-F1**, though `94.4%` of test sessions still overlap in 48-hour greenhouse episodes.
- **Tier 2 (`Episode-Disjoint`, 0% shared weather windows across unseen greenhouses, 13 multi-episode classes):** Six major classes originate from $<3$ episodes; on unseen greenhouses, deep sequence convolutions (`M1-Temp`: `43.6%`) overfit episode trajectories compared to compact summary statistics (`M1-Stats`: `72.1%`), and unimodal vision (`86.3%` / `0.732` F1) matches multimodal fusion (`85.8%` / `0.720` F1).

![Three-Tier Shortcut Audit](results/figures/fig1_leakage_tiers.png)

| Benchmark Tier (3-Seed Mean ± SD) | Shared CSVs | Ep. Overlap | `M0` (Camera) Acc / F1 | `M1-Stats` (IoT) Acc / F1 | `M1-Temp` (IoT) Acc / F1 | `E2-Concat` Acc / F1 | `E2-FiLM` Acc / F1 |
|---|---:|---:|---|---|---|---|---|
| **Tier 0: Random Split** (`N=5,660`, 19 cls) | 95.7% | 99.8% | 96.4% / 0.901 | 94.4% / 0.833 | 95.3% / 0.867 | 97.3% / 0.917 | **97.3% / 0.918** |
| **Tier 1: Session-Disjoint** (`N=5,660`, 19 cls) | **0.0%** | 94.4% | 89.7% / 0.731 | 84.5% / 0.693 | 84.7% / 0.677 | 91.2% / 0.773 | **92.2% / 0.801** |
| **Tier 2: Episode-Disjoint** (`N=4,776`, 13 cls) | **0.0%** | **0.0%** | **86.3% / 0.732** | 72.1% / 0.488 | 43.6% / 0.315 | 85.8% / 0.720 | 84.6% / 0.686 |

---

### 2. Hardware Fault-Tolerance, Controlled Ablations & Clean-Only Test-Time Routing
Standard clean-trained fusion heads (`Concat`, `GMU`, `FiLM`, `Cross-Attention`) collapse under optical/photometric camera failures (`56.6%–65.9%`) and simultaneous camera+sensor noise (`22.3%–25.4%`). We evaluate three fault-resilient paradigms under shared per-seed backbones (`motion_blur`, `overexposure`, and all `severity-5` corruptions held out strictly unseen):

1. **`FTRM-Net` (Fault-Tolerant Reliability-Routed Network):** Combines 5D physics health descriptors, calibrated predictive entropy, cross-modal Jensen–Shannon disagreement, oracle NLL routing supervision, and hard presence masking — guaranteeing **exact floating-point unimodal recovery (`diff = 0.00e+00`)** when hardware unplugs, **`87.0%–89.3%`** under severe camera degradation, **`81.8%`** under joint noise (`92.2%` at 80% selective coverage), and transparent `0–100%` modality trust attribution.
2. **`GMU + CorrAug` (Equal-Augmentation Ablation):** Training a standard Gated Multimodal Unit on the identical corruption + modality-dropout curriculum matches or slightly exceeds `FTRM-Net` on raw accuracy (`91.9%` vs `91.1%` clean; `87.8%` vs `86.9%` unseen blur), demonstrating that **fault-augmented training** accounts for the bulk of raw accuracy gains while `FTRM-Net` provides exact unplugged invariance and interpretable fault attribution.
3. **`TTR-OOD` (Clean-Only Test-Time OOD Router):** Trained **100% on clean data** (`0` synthetic corruptions, preserving the full **`92.2%`** clean `FiLM` ceiling with `0.0%` clean penalty), yet rescues camera-corrupted accuracy from `65.9% -> 84.0%` (seen types) and `58.8% -> 77.0%` (extreme Severity-5) on monitored greenhouses via clean-manifold anomaly decay.

![Fault Tolerance Suite](results/figures/fig2_fault_tolerance_suite.png)

| Failure Group (`Session-Disjoint`, 3-Seed Mean) | `M0` (Camera) | `E2-FiLM` (Clean) | **`TTR-OOD` (Clean-Only)** | `GMU + CorrAug` (Ablation) | **`FTRM-Net` (Proposed)** |
|---|---|---|---|---|---|
| **1. Both Clean** | 89.7% / 0.731 | **92.2% / 0.801** | **92.2% / 0.801** | 91.9% / 0.779 | 91.1% / 0.764 |
| **2. Missing Stream (Unplugged)** | 51.0% / 0.371 | 87.1% / 0.716 | 87.2% / 0.708 | **87.6% / 0.723** | 87.2% / 0.704 |
| **3. Camera Corrupted (Sev 3)** | 34.0% / 0.196 | 65.9% / 0.540 | 84.0% / 0.672 | 88.5% / 0.728 | **89.3% / 0.736** |
| **4. Camera Unseen (`motion_blur`, `glare`)** | 42.9% / 0.252 | 81.0% / 0.615 | 83.7% / 0.654 | **87.8% / 0.719** | 86.9% / 0.693 |
| **5. Camera Extreme (Sev 5)** | 20.6% / 0.099 | 58.8% / 0.477 | 77.0% / 0.615 | 86.5% / 0.701 | **87.0% / 0.703** |
| **6. Sensor Drift / Noise (Sev 3)** | 89.7% / 0.731 | 87.3% / 0.701 | 86.9% / 0.703 | **90.1% / 0.752** | 89.8% / 0.745 |
| **7. Sensor Extreme (Sev 5)** | **89.7%** / 0.731 | 87.2% / 0.699 | 89.6% / 0.730 | 89.4% / **0.741** | 89.2% / 0.735 |
| **8. Simultaneous Joint Noise** | 16.5% / 0.027 | 25.4% / 0.152 | 21.4% / 0.119 | 81.3% / 0.599 | **81.8% / 0.614** |

![Modality Trust Routing](results/figures/fig3_modality_trust_routing.png)

---

### 3. Operational Impact of Episode Shift on Early-Exit Compute & Conformal Guarantees
Evaluating deployment optimizations across `Session-Disjoint` vs. `Episode-Disjoint` exposes why intra-greenhouse validation overstates cross-farm readiness:
- **Sensor-First Adaptive Early-Exit:** Screening cheap sensor telemetry (`0.02M` FLOPs) before waking `MobileNetV3-Large` (`219M` FLOPs) saves **77.9% of camera compute** at **zero accuracy loss (`92.3%`)** within monitored episodes, whereas on unseen greenhouses (`Episode-Disjoint`) compute savings drop to **6.4%** before accuracy degrades steeply.
- **Split Conformal Risk Calibration (`95%` nominal coverage):** Non-exchangeable greenhouse episodes reduce clean empirical coverage to `89.6%` (`Session-Disjoint`) and `87.0%` (`Episode-Disjoint`), collapsing further (`3.1%–41.1%`) under severe unmodeled covariate shift.

![Episode Shift Breakdown](results/figures/fig5_episode_shift_breakdown.png)

---

## Repository Structure

```text
greenhouse-multimodal-bench/
├── paper/                      # Full 2-column LaTeX manuscript (main.tex, references.bib, main.pdf)
├── docs/
│   ├── QUICK_STUDY_GUIDE.md    # Concise plain-English study & shortcut-detective guide
│   └── ARCHITECTURE_AND_PROTOCOL.md
├── src/
│   ├── prepare_benchmark.py    # Raw DACON 5,767 parser, VPD physics & 3-tier split generator
│   ├── corruptions.py          # Optical/photometric camera & telemetry corruptions + 5D health stats
│   ├── models.py               # MobileNetV3-L, StaticIoT, TCN+BiGRU, Concat/GMU/FiLM/Attn, FTRM-Net, TTR-OOD
│   ├── metrics.py              # Temperature scaling, Macro-F1, ECE, AURC, conformal & early-exit metrics
│   ├── run_benchmark.py        # 3-seed x 3-regime x 21-scenario training & evaluation runner
│   ├── run_deployment_studies.py
│   └── make_figures_and_tables.py
├── splits/                     # Master 5,767 metadata + 9 deterministic split JSONs (0% leak verified)
├── results/                    # Saved audit JSONs, 3-seed metric CSVs, summary tables & PNG figures
└── tests/                      # Automated CPU pytest suite (split disjointness & router math invariants)
```

---

## Quick Verification & Full Reproduction

```bash
# 1. Install dependencies (CPU sufficient for tests & figure/table regeneration)
pip install -r requirements.txt
pip install pytest

# 2. Run automated split-disjointness & exact-recovery tests (<10s, no raw dataset needed)
python -m pytest tests -v

# 3. Deterministically regenerate all summary tables and PNG/PDF figures from saved logs
python src/make_figures_and_tables.py
```

To retrain all models from raw data (~25 minutes on a single RTX 3070 GPU):
1. Download `train.zip` and `train.csv` from the [LG AI Research / DACON Crop Disease Competition](https://dacon.io/competitions/official/235870/data) and extract into `data/raw/` (`data/raw/train.csv` and `data/raw/train/<id>/`).
2. Run:
   ```bash
   python src/prepare_benchmark.py
   python src/run_benchmark.py --seeds 42 123 999
   python src/run_deployment_studies.py
   python src/make_figures_and_tables.py
   ```

---

## Author & License

**Author:** Ishmam Rashid Bhuiyan (Department of Computer Science and Engineering, BRAC University, Dhaka, Bangladesh).

Code is released under the [MIT License](LICENSE). Raw images and greenhouse logs remain subject to the DACON competition terms and are not redistributed in this repository.
