# Quick Study & Interview Recall Guide

> **Purpose of this file:** A fast, plain-English 5-minute refresher so you can recall every single finding, equation, and design choice before a graduate-school interview or thesis discussion — plus the exact 5-step playbook used to uncover the hidden shortcut in this dataset.

---

## 1. The 60-Second Elevator Pitch (For Grad-School Interviews)

> *"In smart-agriculture AI, papers often report 97%–99% accuracy by fusing leaf photos with greenhouse IoT sensors (temperature, humidity, dew point). I audited the official LG AI Research / DACON benchmark (5,767 labeled samples across 25 crop-disease-stage classes) and discovered a two-level shortcut: first, standard random splits share byte-identical 48-hour sensor logs across 95.7% of test samples, allowing a zero-learning hash lookup to score 90.9%. Second, using graph connected components over shared sensor timestamps, I showed all 5,767 samples originate from just 98 physical greenhouse episodes. I then built a three-tier benchmark (`Random`, `Session-Disjoint`, and `Episode-Disjoint`) and evaluated fault-tolerant multimodal routing (`FTRM-Net`, clean-only OOD routing `TTR-OOD`, early-exit compute gating, and split conformal prediction) across 21 hardware-failure scenarios. Our key finding is dual: within monitored greenhouses (`Session-Disjoint`), fault-tolerant routing rescues camera/sensor failures by +18% to +56% and cuts 78% of camera compute; across completely unseen greenhouses (`Episode-Disjoint`), IoT shortcuts collapse, camera-only vision dominates (`86.3%`), early-exit savings drop to `6.4%`, and conformal coverage breaks — proving why future agricultural IoT benchmarks must enforce episode-grouped evaluation."*

---

## 2. Five Facts to Remember Cold

1. **Dataset Size & Real Labels:** Official LG/DACON `train.zip` has **5,767 real human-labeled samples** across **6 crops** and **25 `crop_disease_stage` classes** (`19` classes have $\ge 30$ samples = `5,660` rows; the `51,906` competition `test.zip` has no ground-truth labels and is excluded).
2. **Raw CSV Cleaning Bug We Fixed:** `764 / 5,767` raw Korean sensor CSVs interleave **two sensor loggers at identical timestamps** (up to 590 rows, stored newest-first). We deduplicated by timestamp onto a chronological **48-hour (`288 × 10-min`)** grid and added physical plant-pathology channels: **Vapor Pressure Deficit (`VPD`)**, **Dew-Point Depression (`Temp - DewPoint`, leaf wetness)**, and **Thermal Swing**.
3. **The Three Split Tiers (Why Accuracy Drops at Each Step):**
   - **Tier 0 — Random Split (`97.3%` fusion acc):** `95.7%` of test rows share the exact same CSV file with train. A zero-learning SHA-1 lookup table gets **`90.85%`**.
   - **Tier 1 — Session-Disjoint (`92.2%` fusion vs `89.7%` camera):** `0%` shared CSV files, **still shares `94.4%` overlapping 48-hour greenhouse episodes** (photos taken 10–30 minutes apart in the same room).
   - **Tier 2 — Episode-Disjoint (`86.3%` camera vs `85.8%` fusion):** `0%` shared weather hours (truly unseen greenhouses across 13 multi-episode classes). Sensors drop (`72.1%` static stats, `43.6%` deep sequence TCN) because 98 rooms total is too few to learn universal weather-to-disease biology instead of room fingerprints.
4. **What Our Fault-Tolerant Routers Do (`FTRM-Net` & `TTR-OOD`):**
   - Clean-trained fusion (`FiLM`, `Concat`, `GMU`) crashes when a camera blurs (`57%–66%`) or both streams get noisy (`22%–25%`).
   - **`FTRM-Net`** (fault-trained router with physics health stats + entropy + JS conflict + hard unplugged mask) holds **`87%–89%`** on severe/unseen camera blur, **`81.8%`** on joint noise, guarantees **exact `0.0` error recovery** when a sensor unplugs (`100% / 0%` trust switch), and spikes uncertainty **`7.6×`** when both fail.
   - **Fair Ablation Lesson:** A simpler gated unit trained on the same simulated corruptions (`GMU + CorrAug`) ties `FTRM-Net` on accuracy — proving **fault-augmented training** drives raw corruption survival, while `FTRM-Net` adds exact unplugged recovery and explicit `0–100%` trust attribution.
   - **`TTR-OOD` (Clean-Only Test-Time Router):** Trains on **100% clean data only** (zero synthetic corruptions, `0.0%` clean accuracy loss at `92.2%`), yet still rescues blurry/noisy cameras from `59%–66%` up to **`77%–84%`** on monitored greenhouses (`Session-Disjoint`).
5. **Why Early-Exit & Conformal Collapse Across Unseen Farms:**
   - **Sensor-First Early-Exit** saves **77.9% of camera FLOPs** inside monitored greenhouses (`Session-Disjoint`), dropping to **6.4%** on unseen greenhouses (`Episode-Disjoint`).
   - **Split Conformal Prediction (`95%` target)** hits only `87.0%` on unseen greenhouses and `11.8%–41.1%` under corruption because grouped episodes violate statistical exchangeability.

---

## 3. Reusable Playbook: How to Catch Hidden Shortcuts in Any Future Research Dataset

Whenever a model looks "too good to be true" in your future M.S./Ph.D. research, run these **5 diagnostic checks** in order:

1. **Hash Every Raw File (`Exact Duplicate / Group Check`):**
   - Compute `SHA-1` (or `MD5`) of every auxiliary input (sensor CSV, patient table, audio clip, background crop). Check what `%` of test hashes also appear in train.
2. **Build a "Dumb Zero-Learning Lookup" Baseline:**
   - Before training deep neural nets, test a 5-line dictionary: `hash -> majority training label`. If a lookup table gets `90%` and your neural net gets `94%`, your neural net is memorizing IDs, not learning physics!
3. **Link Overlapping Windows into a Graph (`Connected Components`):**
   - Time-series data sliced at `9:30 AM` and `9:40 AM` have different file hashes, yet share `99%` of their data points! Link any two samples that share an exact `(timestamp, value)` reading using Union-Find (`Disjoint Set Union`). The connected components reveal the **true independent physical recordings ("episodes")**.
4. **Check Group Count Per Class (`Identifiability Audit`):**
   - Count unique episodes per class (`df.groupby("label")["episode_id"].nunique()`). If a disease only comes from 1–2 episodes/hospitals/farms, no split can separate disease biology from room/scanner bias!
5. **Always Pair Proposed Architectures With an Equal-Augmentation Simple Baseline:**
   - If your new model uses special training data (like corrupted inputs or mixup), train the simplest baseline (`MLP` / `GMU`) on that *exact same* data. That immediately tells you (before a reviewer does!) how much gain comes from the **data recipe** vs. the **architecture**.
