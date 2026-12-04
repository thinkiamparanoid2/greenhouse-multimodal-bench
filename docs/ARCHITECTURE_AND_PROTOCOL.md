# Technical Architecture & Evaluation Protocol

This document specifies the exact preprocessing equations, split-construction constraints, neural architectures, and evaluation metrics implemented in `src/`.

---

## 1. Chronological Microclimate Tensor & Pathology Physics (`src/prepare_benchmark.py`)

Each official DACON sample $i \in \{1,\dots,5767\}$ consists of an RGB leaf image $I_i$ and a reverse-chronological greenhouse log CSV. Because `764 / 5,767` logs interleave dual loggers at identical timestamps `측정시각`, rows are grouped by timestamp, averaged across non-missing readings, and sorted oldest-to-newest onto a uniform $T = 288$ step ($48\text{ h} \times 10\text{ min}$) grid.

Alongside the 9 universal greenhouse measurements — indoor air temperature $(T_{\text{avg}}, T_{\text{max}}, T_{\text{min}})$, relative humidity $(\text{RH}_{\text{avg}}, \text{RH}_{\text{max}}, \text{RH}_{\text{min}})$, and dew point $(D_{\text{avg}}, D_{\text{max}}, D_{\text{min}})$ — we derive three agronomic microclimate drivers at every step $t$:

1. **Vapor Pressure Deficit ($\text{VPD}_t$, kPa)** via the Magnus–Tetens equation:
   $$e_s(T) = 0.61078 \exp\!\left(\frac{17.27\, T}{T + 237.3}\right), \qquad \text{VPD}_t = \max\!\big(0,\; e_s(T_{\text{avg},t})\cdot (1 - \text{RH}_{\text{avg},t}/100)\big)$$
2. **Dew-Point Depression ($\Delta T_{\text{dew},t} = T_{\text{avg},t} - D_{\text{avg},t}$, $^\circ\text{C}$):** Approaches $0^\circ\text{C}$ as leaf-surface condensation forms.
3. **Intra-step Thermal Swing ($\Delta T_{\text{swing},t} = \max(0, T_{\text{max},t} - T_{\text{min},t})$, $^\circ\text{C}$).**

Appending the binary observation indicator $v_t \in \{0, 1\}$ yields universal sequence tensor $X_{\text{seq}} \in \mathbb{R}^{288 \times 13}$ (100% coverage across all greenhouses, avoiding optional-sensor hardware-presence shortcuts) and static summary vector $X_{\text{stats}} \in \mathbb{R}^{72}$ (`mean, std, min, max, median, last` over channels $0..11$). Standardization statistics $(\mu, \sigma)$ are fit exclusively on observed training timesteps.

---

## 2. Three-Tier Split Construction (`splits/`)

- **Episode Graph Construction:** Two samples $(i, j)$ are linked in an undirected graph if their raw CSVs share any `(timestamp, T_avg, RH_avg, D_avg)` tuple at hourly checkpoints or boundaries. Connected components partition the `5,767` samples (`785` unique CSV SHA-1 hashes) into **98 physical greenhouse episodes** with zero shared telemetry readings between distinct episodes.
- **Tier 0 (`random_19cls`, $N=5,660$, 19 classes $\ge 30$ rows):** Stratified 70/15/15 random sample split (`3,962 / 849 / 849`).
- **Tier 1 (`session_disjoint_19cls`, $N=5,660$, 19 classes):** Multi-label coverage-aware group split over `session_sha1` (`3,962 / 849 / 849`), enforcing $\mathcal{S}_{\text{train}} \cap \mathcal{S}_{\text{val}} = \mathcal{S}_{\text{train}} \cap \mathcal{S}_{\text{test}} = \mathcal{S}_{\text{val}} \cap \mathcal{S}_{\text{test}} = \emptyset$ and full 19-class presence in every partition.
- **Tier 2 (`episode_disjoint_strict`, $N=4,776$, 13 classes with $\ge 30$ rows and $\ge 3$ episodes):** Group split over `episode_id` (`3,341 / 718 / 717`), enforcing zero overlapping 48-hour windows across partitions.

---

## 3. Model Architectures (`src/models.py`)

All multimodal heads operate on identical per-seed unimodal backbones (`feat_dim = 128`):
- **Visual Backbone (`ImageBackbone`):** `MobileNetV3-Large` (`IMAGENET1K_V2`; blocks `0..8` frozen, `9..16` fine-tuned) $\rightarrow$ LayerNorm projection $z_{\text{img}} \in \mathbb{R}^{128}$, logits $\ell_{\text{img}}$, and 5D physics image-health vector $q_{\text{img}}$ (log-Laplacian variance, luminance mean/std, pixel clipping fraction, high-to-mid spatial gradient ratio).
- **Microclimate Backbones:**
  - `StaticIoTMLP`: `72 -> 128 -> 128` LayerNorm-GELU MLP.
  - `TemporalIoTBackbone`: `Conv1d` stem + 3 dilated residual 1D-TCN blocks (`dilations = 1, 3, 9`) + `BiGRU` + valid-masked temporal attention + valid-masked 60D global summary branch $\rightarrow$ $z_{\text{iot}} \in \mathbb{R}^{128}$, logits $\ell_{\text{iot}}$, and 5D stream-health vector $q_{\text{iot}}$ (valid step fraction, mean & 95th-percentile $|z|$, step jitter, dead-channel fraction).
- **Fault-Tolerant Reliability Router (`FTRMRouter`):**
  Given presence mask $m = (m_{\text{img}}, m_{\text{iot}}) \in \{0, 1\}^2$ and validation-fitted temperatures $(T_{\text{img}}, T_{\text{iot}})$, computes calibrated distributions $p_k = \text{softmax}(\ell_k / T_k)$, normalized entropies $\tilde{H}_k$, top-2 margins, and gated symmetric Jensen–Shannon divergence $D_{\text{JS}}(p_{\text{img}} \parallel p_{\text{iot}})$. Reliability logits $r_k$ are masked with $-\infty$ when $m_k = 0$, yielding $w = \text{softmax}(r)$ and:
  $$\ell_{\text{final}} = (1 - \alpha m_{\text{both}})\big(w_{\text{img}}\tilde{\ell}_{\text{img}} + w_{\text{iot}}\tilde{\ell}_{\text{iot}}\big) + (\alpha m_{\text{both}})\, f_{\text{denoise}}(z_{\text{img}}, z_{\text{iot}}, w)$$
  where $m_{\text{both}} = m_{\text{img}} m_{\text{iot}}$. When $m_{\text{both}} = 0$, $\ell_{\text{final}} \equiv \tilde{\ell}_k$ identically (**Exact Unimodal Recovery**).
- **Training-Free Clean-Only OOD Router (`CleanOnlyOODRouter` / `TTR-OOD`):**
  Fits clean training moments $(\mu_k, \sigma_k)$ over $[q_k, \|z_k\|_2]$ and calibrates 95th-percentile anomaly thresholds $\tau_k$ strictly on clean validation data (`0` synthetic corruptions). At test time, excess anomaly $e_k = \max(0, d_k(x) - \tau_k)$ decays reliability via $\rho_k = m_k \exp(-0.85 e_k)$, preserving 100% of `FiLM` predictions inside the clean manifold while smoothly routing to the healthy unimodal stream under OOD degradation.
