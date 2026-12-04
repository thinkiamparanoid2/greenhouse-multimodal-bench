"""FINAL DECISIVE SCOPE TEST (Strict Validation-Only Calibration, ZERO Corruption Training).

Tests all three candidate research directions on BOTH:
  - session_disjoint_19cls (0% shared CSVs, 19 classes)
  - episode_disjoint_strict (0% overlapping 48h windows, 13 classes)
across 3 seeds (42, 123, 999), with ZERO synthetic corruption exposure during training
and ZERO test-set hyperparameter peeking:

  Test A (Zero-Corruption-Training OOD Reliability Router):
    Can a 100% clean-trained system (using only clean-train Mahalanobis/z-score health stats
    + clean-val 95th-percentile thresholds) preserve 100% of FiLM's clean accuracy while
    rescuing unseen camera, sensor, missing-modality, and joint failures?

  Test B (Sensor-Triggered Early-Exit Edge Compute Tradeoff):
    How much camera/CNN compute (% of 219M-FLOP wakeups) can be saved for <1% accuracy drop
    on Session-Disjoint vs Strict Episode-Disjoint?

  Test C (Split Conformal Prediction / Risk Control):
    Does clean-val Split Conformal guarantee >= (1 - alpha) coverage on clean test, and how
    does prediction-set size |C(x)| behave under unseen corruptions?
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from corruptions import compute_image_health, compute_iot_health, normalize_imagenet
from metrics import compute_classification_metrics, fit_temperature
from models import ImageBackbone, StandardFusionHead, StaticIoTMLP, TemporalIoTBackbone
from run_benchmark import (
    CACHE_NPZ,
    CKPT_DIR,
    RESULTS_DIR,
    SPLITS_DIR,
    TEST_SCENARIOS,
    extract_multimodal_pass,
    seed_everything,
    standardize_iot_seq,
    standardize_iot_stats,
    train_image_backbone,
    train_iot_model,
    train_standard_fusion,
)


class CleanOnlyOODRouter:
    """100% Training-Free / Clean-Only Test-Time Reliability Router.
    Fits ONLY on clean training/validation statistics (never sees a single corrupted sample!).
    """

    def __init__(
        self,
        q_img_tr: torch.Tensor,
        z_img_tr: torch.Tensor,
        q_iot_tr: torch.Tensor,
        z_iot_tr: torch.Tensor,
        q_img_va: torch.Tensor,
        z_img_va: torch.Tensor,
        lg_img_va: torch.Tensor,
        q_iot_va: torch.Tensor,
        z_iot_va: torch.Tensor,
        lg_iot_va: torch.Tensor,
        temp_img: float,
        temp_iot: float,
        temp_film: float,
    ):
        # Clean distribution moments (diagonal Mahalanobis on health + L2 embedding norm)
        self.temp_img = temp_img
        self.temp_iot = temp_iot
        self.temp_film = temp_film

        feat_i_tr = self._desc(q_img_tr, z_img_tr)
        feat_t_tr = self._desc(q_iot_tr, z_iot_tr)

        self.mu_i = feat_i_tr.mean(dim=0, keepdim=True)
        self.sd_i = feat_i_tr.std(dim=0, keepdim=True).clamp_min(1e-3)
        self.mu_t = feat_t_tr.mean(dim=0, keepdim=True)
        self.sd_t = feat_t_tr.std(dim=0, keepdim=True).clamp_min(1e-3)

        # Calibrate in-distribution 95th-percentile OOD thresholds strictly on CLEAN VAL
        di_va = self._ood_score(q_img_va, z_img_va, lg_img_va, self.mu_i, self.sd_i, temp_img)
        dt_va = self._ood_score(q_iot_va, z_iot_va, lg_iot_va, self.mu_t, self.sd_t, temp_iot)
        self.tau_i = float(torch.quantile(di_va, 0.95).item())
        self.tau_t = float(torch.quantile(dt_va, 0.95).item())

    @staticmethod
    def _desc(q: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        z_norm = z.norm(dim=1, keepdim=True)
        return torch.cat([q, z_norm], dim=1)

    @classmethod
    def _ood_score(
        cls,
        q: torch.Tensor,
        z: torch.Tensor,
        lg: torch.Tensor,
        mu: torch.Tensor,
        sd: torch.Tensor,
        temp: float,
    ) -> torch.Tensor:
        d = cls._desc(q, z)
        z_dist = ((d - mu) / sd).abs().mean(dim=1)
        probs = torch.softmax(lg / max(temp, 0.05), dim=1)
        ent = -(probs * probs.clamp_min(1e-8).log()).sum(dim=1) / math.log(max(lg.shape[1], 2))
        return z_dist + 1.5 * ent

    def predict(
        self,
        pack: dict[str, torch.Tensor],
        film_logits_cpu: torch.Tensor,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        qi, zi, lgi = pack["q_img"], pack["z_img"], pack["lg_img"]
        qt, zt, lgt = pack["q_iot"], pack["z_iot"], pack["lg_iot"]
        pm = pack["pmask"]  # [N, 2]

        di = self._ood_score(qi, zi, lgi, self.mu_i, self.sd_i, self.temp_img)
        dt = self._ood_score(qt, zt, lgt, self.mu_t, self.sd_t, self.temp_iot)

        # Excess OOD anomaly above clean-val 95th percentile (>= 0)
        ex_i = F.relu(di - self.tau_i)
        ex_t = F.relu(dt - self.tau_t)

        # Reliability decays smoothly from 1.0 ONLY when anomaly exceeds clean-val threshold!
        rel_i = torch.exp(-0.85 * ex_i) * pm[:, 0]
        rel_t = torch.exp(-0.85 * ex_t) * pm[:, 1]

        # Co-health factor in [0, 1]: ~1.0 on clean in-distribution data -> preserves 100% FiLM!
        co_clean = (rel_i * rel_t).unsqueeze(1)

        denom = (rel_i + rel_t).clamp_min(1e-8)
        w_img = (rel_i / denom).unsqueeze(1)
        w_iot = (rel_t / denom).unsqueeze(1)
        # Fallback if both missing
        both_zero = (pm[:, 0] < 0.5) & (pm[:, 1] < 0.5)
        w_img[both_zero] = 0.5
        w_iot[both_zero] = 0.5

        p_film = torch.softmax(film_logits_cpu / max(self.temp_film, 0.05), dim=1)
        p_img = torch.softmax(lgi / max(self.temp_img, 0.05), dim=1)
        p_iot = torch.softmax(lgt / max(self.temp_iot, 0.05), dim=1)

        p_fallback = w_img * p_img + w_iot * p_iot
        p_out = co_clean * p_film + (1.0 - co_clean) * p_fallback
        logits_out = p_out.clamp_min(1e-8).log()

        # Joint uncertainty: predictive uncertainty + minimum excess OOD (both broken!)
        unc = (1.0 - p_out.max(dim=1).values) + 0.15 * torch.tanh(torch.minimum(ex_i, ex_t))
        weights = torch.cat([w_img, w_iot], dim=1).numpy()
        return logits_out.numpy(), unc.numpy(), weights


def run_final_tests() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    raw_cache = np.load(CACHE_NPZ, allow_pickle=True)
    cache = {k: raw_cache[k] for k in raw_cache.files}
    seeds = [42, 123, 999]

    opt_a_rows = []
    opt_b_rows = []
    opt_c_rows = []

    for regime in ("session_disjoint_19cls", "episode_disjoint_strict"):
        for seed in seeds:
            split = json.loads((SPLITS_DIR / f"{regime}_seed{seed}.json").read_text())
            classes: list[str] = split["classes"]
            cls_to_idx = {c: i for i, c in enumerate(classes)}
            y_all = np.array([cls_to_idx.get(str(lbl), -1) for lbl in cache["labels"]], dtype=np.int64)
            images_u8 = cache["images_u8"]
            tr_idx, va_idx, te_idx = split["train_master_idx"], split["val_master_idx"], split["test_master_idx"]

            seq_std, _, _ = standardize_iot_seq(cache["iot_seq"], tr_idx)
            stats_std, _, _ = standardize_iot_stats(cache["iot_stats"], tr_idx)

            # Load cached clean M0_Image
            ckpt_sub = CKPT_DIR / f"{regime}_seed{seed}"
            img_model = ImageBackbone(num_classes=len(classes), feat_dim=128, pretrained=False).to(device)
            img_model.load_state_dict(torch.load(ckpt_sub / "m0_image.pt", map_location=device))
            img_model.eval()

            va_ds = TensorDataset(torch.from_numpy(images_u8[va_idx]), torch.from_numpy(y_all[va_idx]))
            val_lg_i, val_y_t = [], []
            with torch.no_grad():
                for xb_u8, yb in DataLoader(va_ds, batch_size=128, shuffle=False):
                    _, lg = img_model(normalize_imagenet(xb_u8.to(device).float().div_(255.0)))
                    val_lg_i.append(lg.float())
                    val_y_t.append(yb.to(device))
            temp_img = fit_temperature(torch.cat(val_lg_i), torch.cat(val_y_t))

            # Train clean Static IoT & clean Temporal IoT â€” pick best IoT encoder strictly on CLEAN VAL!
            stats_model, temp_stats = train_iot_model("stats", stats_std, y_all, tr_idx, va_idx, classes, seed, device)
            temp_model, temp_iot_seq = train_iot_model("temporal", seq_std, y_all, tr_idx, va_idx, classes, seed, device)

            with torch.no_grad():
                _, lg_s_va = stats_model(torch.from_numpy(stats_std[va_idx]).to(device))
                _, lg_t_va = temp_model(torch.from_numpy(seq_std[va_idx]).to(device))
            f1_s_va = compute_classification_metrics(lg_s_va.cpu().numpy(), y_all[va_idx], classes)["macro_f1"]
            f1_t_va = compute_classification_metrics(lg_t_va.cpu().numpy(), y_all[va_idx], classes)["macro_f1"]
            print(f"[{regime} | s={seed}] Clean Val IoT F1 -> Stats={f1_s_va:.4f}, Temp={f1_t_va:.4f}")

            # Extract clean multimodal packs (using Temporal IoT for uniform 21-scenario sensor corruption support,
            # AND also evaluate Stats IoT for Early-Exit Option B!)
            clean_tr = extract_multimodal_pass(img_model, temp_model, images_u8, seq_std, y_all, tr_idx, device)
            clean_va = extract_multimodal_pass(img_model, temp_model, images_u8, seq_std, y_all, va_idx, device)
            clean_te = extract_multimodal_pass(img_model, temp_model, images_u8, seq_std, y_all, te_idx, device)

            # Clean-only Fusion Baselines
            concat_m, temp_concat = train_standard_fusion("concat", clean_tr, clean_va, classes, seed, device)
            gated_m, temp_gated = train_standard_fusion("gated", clean_tr, clean_va, classes, seed, device)
            film_m, temp_film = train_standard_fusion("film", clean_tr, clean_va, classes, seed, device)

            # Build 100% Clean-Trained OOD Router (ZERO corruption exposure!)
            tt_router = CleanOnlyOODRouter(
                clean_tr["q_img"], clean_tr["z_img"], clean_tr["q_iot"], clean_tr["z_iot"],
                clean_va["q_img"], clean_va["z_img"], clean_va["lg_img"],
                clean_va["q_iot"], clean_va["z_iot"], clean_va["lg_iot"],
                temp_img, temp_iot_seq, temp_film,
            )

            # ---------------- TEST A: Zero-Corruption-Training Fault Survival ----------------
            for sc_name, sc_cat, _, ic, isev, tc, tsev, pmode in TEST_SCENARIOS:
                pack = extract_multimodal_pass(
                    img_model, temp_model, images_u8, seq_std, y_all, te_idx, device,
                    img_corr=ic, img_sev=isev, iot_corr=tc, iot_sev=tsev,
                    present_mode=pmode, corr_seed=seed * 1000 + 17,
                )
                y_te = pack["y"].numpy()
                zi_d, zt_d = pack["z_img"].to(device), pack["z_iot"].to(device)

                with torch.no_grad():
                    lg_con = concat_m(zi_d, zt_d).cpu()
                    lg_gat = gated_m(zi_d, zt_d).cpu()
                    lg_flm = film_m(zi_d, zt_d).cpu()

                lg_tt, unc_tt, _ = tt_router.predict(pack, lg_flm)

                for mname, lg_np, t_sc, unc_np in [
                    ("M0_Image_Clean", pack["lg_img"].numpy() if pmode != "missing_img" else np.zeros_like(pack["lg_img"].numpy()), temp_img, None),
                    ("E2_Concat_Clean", lg_con.numpy(), temp_concat, None),
                    ("E2_Gated_Clean", lg_gat.numpy(), temp_gated, None),
                    ("E2_FiLM_Clean", lg_flm.numpy(), temp_film, None),
                    ("TTR_OOD_Clean", lg_tt, 1.0, unc_tt),
                ]:
                    met = compute_classification_metrics(lg_np, y_te, classes, temperature=t_sc, uncertainty=unc_np)
                    opt_a_rows.append({
                        "regime": regime, "seed": seed, "category": sc_cat,
                        "scenario": sc_name, "model": mname, **met,
                    })

            # ---------------- TEST B: Sensor-First Early-Exit (FLOPs vs Accuracy) ----------------
            # Use validation-selected best IoT model (Stats or Temp) to screen cheap sensor stream first!
            use_stats_iot = f1_s_va >= f1_t_va
            with torch.no_grad():
                if use_stats_iot:
                    _, lg_iot_va_b = stats_model(torch.from_numpy(stats_std[va_idx]).to(device))
                    _, lg_iot_te_b = stats_model(torch.from_numpy(stats_std[te_idx]).to(device))
                    t_iot_b = temp_stats
                else:
                    lg_iot_va_b = clean_va["lg_iot"].to(device)
                    lg_iot_te_b = clean_te["lg_iot"].to(device)
                    t_iot_b = temp_iot_seq

                lg_film_te = film_m(clean_te["z_img"].to(device), clean_te["z_iot"].to(device))

            p_iot_te = torch.softmax(lg_iot_te_b / max(t_iot_b, 0.05), dim=1).cpu().numpy()
            p_film_te = torch.softmax(lg_film_te / max(temp_film, 0.05), dim=1).cpu().numpy()
            conf_iot_te = p_iot_te.max(axis=1)
            y_te_clean = y_all[te_idx]

            for thresh in (1.01, 0.95, 0.90, 0.85, 0.80, 0.70, 0.60):
                early_mask = conf_iot_te >= thresh  # True = skip camera!
                cam_wakeup_pct = float((~early_mask).mean() * 100.0)
                # IoT MLP = 0.02M FLOPs; MobileNetV3-L + Fusion = 219.0M FLOPs
                avg_mflops = 0.02 + (cam_wakeup_pct / 100.0) * 219.0
                flops_saved_pct = 100.0 * (1.0 - avg_mflops / 219.02)

                p_comb = np.where(early_mask[:, None], p_iot_te, p_film_te)
                met_b = compute_classification_metrics(np.log(np.maximum(p_comb, 1e-8)), y_te_clean, classes, 1.0)
                opt_b_rows.append({
                    "regime": regime, "seed": seed, "threshold": thresh,
                    "cam_wakeup_pct": cam_wakeup_pct, "flops_saved_pct": flops_saved_pct,
                    "accuracy": met_b["accuracy"], "macro_f1": met_b["macro_f1"],
                })

            # ---------------- TEST C: Split Conformal Prediction (Guaranteed Error Bound) ----------------
            with torch.no_grad():
                lg_film_va = film_m(clean_va["z_img"].to(device), clean_va["z_iot"].to(device)).cpu()
            lg_tt_va, _, _ = tt_router.predict(clean_va, lg_film_va)
            p_va_cal = np.exp(lg_tt_va) / np.exp(lg_tt_va).sum(axis=1, keepdims=True)
            y_va_np = clean_va["y"].numpy()
            # Nonconformity score s_i = 1 - p(y_true)
            scores_va = 1.0 - p_va_cal[np.arange(len(y_va_np)), y_va_np]
            n_va = len(y_va_np)

            for alpha in (0.05, 0.10):
                q_level = min(1.0, math.ceil((n_va + 1) * (1.0 - alpha)) / n_va)
                q_hat = float(np.quantile(scores_va, q_level, method="higher"))

                for sc_name, ic, isev, tc, tsev in [
                    ("clean", "clean", 0, "clean", 0),
                    ("img_defocus_blur_sev5", "defocus_blur", 5, "clean", 0),
                    ("iot_calibration_drift_sev5", "clean", 0, "calibration_drift", 5),
                    ("joint_blur_drift_sev5", "defocus_blur", 5, "calibration_drift", 5),
                ]:
                    pk = extract_multimodal_pass(
                        img_model, temp_model, images_u8, seq_std, y_all, te_idx, device,
                        img_corr=ic, img_sev=isev, iot_corr=tc, iot_sev=tsev, corr_seed=seed * 1000 + 17,
                    )
                    with torch.no_grad():
                        lg_f_c = film_m(pk["z_img"].to(device), pk["z_iot"].to(device)).cpu()
                    lg_tt_c, _, _ = tt_router.predict(pk, lg_f_c)
                    p_te_c = np.exp(lg_tt_c) / np.exp(lg_tt_c).sum(axis=1, keepdims=True)
                    y_te_c = pk["y"].numpy()

                    pred_sets = p_te_c >= (1.0 - q_hat)
                    emp_cov = float(pred_sets[np.arange(len(y_te_c)), y_te_c].mean())
                    avg_set_size = float(pred_sets.sum(axis=1).mean())
                    singleton_frac = float((pred_sets.sum(axis=1) == 1).mean())
                    singleton_mask = pred_sets.sum(axis=1) == 1
                    singleton_acc = (
                        float((p_te_c[singleton_mask].argmax(axis=1) == y_te_c[singleton_mask]).mean())
                        if singleton_mask.any() else float("nan")
                    )
                    opt_c_rows.append({
                        "regime": regime, "seed": seed, "alpha": alpha, "scenario": sc_name,
                        "target_cov": 1.0 - alpha, "empirical_cov": emp_cov,
                        "avg_set_size": avg_set_size, "singleton_frac": singleton_frac,
                        "singleton_acc": singleton_acc,
                    })

    out_dir = RESULTS_DIR / "final_scope_test"
    out_dir.mkdir(parents=True, exist_ok=True)

    df_a = pd.DataFrame(opt_a_rows)
    df_b = pd.DataFrame(opt_b_rows)
    df_c = pd.DataFrame(opt_c_rows)
    df_a.to_csv(out_dir / "option_a_clean_only_ttrouter.csv", index=False)
    df_b.to_csv(out_dir / "option_b_early_exit_compute.csv", index=False)
    df_c.to_csv(out_dir / "option_c_conformal_risk.csv", index=False)

    print("\n================ FINAL VERDICT SUMMARY ================")
    print("\n--- TEST A: 100% CLEAN-TRAINED (ZERO CORRUPTION TRAINING) ROUTING ---")
    sum_a = (
        df_a.groupby(["regime", "seed", "category", "model"], as_index=False)["accuracy"].mean()
        .groupby(["regime", "category", "model"], as_index=False)
        .agg(acc_mean=("accuracy", "mean"))
    )
    print(sum_a.pivot(index=["regime", "category"], columns="model", values="acc_mean").round(4).to_string())

    print("\n--- TEST B: SENSOR-FIRST EARLY-EXIT (FLOPs SAVED vs ACCURACY) ---")
    sum_b = df_b.groupby(["regime", "threshold"], as_index=False).agg(
        flops_saved_pct=("flops_saved_pct", "mean"),
        cam_wakeup_pct=("cam_wakeup_pct", "mean"),
        acc_mean=("accuracy", "mean"),
        f1_mean=("macro_f1", "mean"),
    )
    print(sum_b.round(4).to_string(index=False))

    print("\n--- TEST C: SPLIT CONFORMAL GUARANTEED COVERAGE & SINGLETON SAFETY ---")
    sum_c = df_c.groupby(["regime", "alpha", "scenario"], as_index=False).agg(
        target_cov=("target_cov", "mean"),
        emp_cov=("empirical_cov", "mean"),
        set_size=("avg_set_size", "mean"),
        singleton_frac=("singleton_frac", "mean"),
        singleton_acc=("singleton_acc", "mean"),
    )
    print(sum_c.round(4).to_string(index=False))


if __name__ == "__main__":
    run_final_tests()

