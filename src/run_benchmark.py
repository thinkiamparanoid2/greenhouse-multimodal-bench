"""End-to-end training & comprehensive benchmark runner for Thesis-post:
  1. Leakage Audit Proof: Random (leaked) vs Session-Disjoint vs Episode-Disjoint
  2. Unimodal Baselines: M0 (MobileNetV3-Large), M1-Stats (72D MLP), M1-Temp (TCN+BiGRU+Physics)
  3. Clean-Trained Fusion Baselines: Concat, Gated (GMU), FiLM, Cross-Attention
  4. Corruption-Augmented Ablation: Gated + CorrAug (seen sev 1..3 + modality dropout)
  5. Proposed FTRM-Net: Physics Health + Calibrated Entropy + JS Conflict + Oracle Routing
     + Hard Missing-Modality Exact Recovery + Selective Abstention
  6. Full Evaluation Suite across Clean, Missing-Modality, Seen Corruptions, Unseen Corruptions
     (motion_blur, overexposure), Extreme Severity-5 Corruptions, Joint Failures, and Abstention.
"""
from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from corruptions import (
    apply_image_corruption,
    apply_iot_corruption,
    compute_image_health,
    compute_iot_health,
    normalize_imagenet,
)
from metrics import compute_classification_metrics, fit_temperature
from models import (
    FTRMRouter,
    ImageBackbone,
    StandardFusionHead,
    StaticIoTMLP,
    TemporalIoTBackbone,
)

ROOT = Path(__file__).resolve().parents[1]
CACHE_NPZ = ROOT / "data" / "cache" / "dacon_5767_tensors.npz"
SPLITS_DIR = ROOT / "splits"
CKPT_DIR = ROOT / "checkpoints"
RESULTS_DIR = ROOT / "results"


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def compute_class_weights(y_train: np.ndarray, num_classes: int, device: torch.device) -> torch.Tensor:
    counts = np.bincount(y_train, minlength=num_classes).astype(np.float64)
    # Dampened inverse-frequency weights (sqrt) prevent extreme underconfidence while protecting rare stages
    inv = np.sqrt(len(y_train) / (num_classes * np.maximum(counts, 1.0)))
    inv = inv / inv.mean()
    return torch.tensor(inv, dtype=torch.float32, device=device)


def standardize_iot_seq(
    seq_all: np.ndarray, train_idx: list[int]
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fit mean/std strictly on observed timesteps of train_idx for channels 0..11."""
    tr = seq_all[train_idx]  # [N_tr, T, 13]
    valid = tr[:, :, 12] > 0.5
    vals = tr[:, :, :12][valid]  # [M, 12]
    mean = vals.mean(axis=0).astype(np.float32)
    std = np.maximum(vals.std(axis=0), 1e-4).astype(np.float32)

    out = seq_all.copy().astype(np.float32)
    mask_all = out[:, :, 12:13]
    out[:, :, :12] = ((out[:, :, :12] - mean.reshape(1, 1, 12)) / std.reshape(1, 1, 12)) * mask_all
    return out, mean, std


def standardize_iot_stats(
    stats_all: np.ndarray, train_idx: list[int]
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    tr = stats_all[train_idx]
    mean = tr.mean(axis=0).astype(np.float32)
    std = np.maximum(tr.std(axis=0), 1e-4).astype(np.float32)
    return ((stats_all - mean) / std).astype(np.float32), mean, std


def augment_images_gpu(img_01: torch.Tensor) -> torch.Tensor:
    """Fast GPU leaf augmentation: random flips, 90-deg rotations, random resized crop, mild jitter."""
    B, C, H, W = img_01.shape
    x = img_01
    if random.random() < 0.5:
        x = torch.flip(x, dims=[3])
    if random.random() < 0.25:
        x = torch.flip(x, dims=[2])
    # Random pad + crop (simulates scale/translation variance)
    pad = 16
    x_pad = F.pad(x, (pad, pad, pad, pad), mode="reflect")
    top = random.randint(0, 2 * pad)
    left = random.randint(0, 2 * pad)
    x = x_pad[:, :, top:top + H, left:left + W]
    # Mild clean photometric jitter (+/- 8%)
    gain = 1.0 + (torch.rand((B, 1, 1, 1), device=x.device, dtype=x.dtype) - 0.5) * 0.16
    bias = (torch.rand((B, 1, 1, 1), device=x.device, dtype=x.dtype) - 0.5) * 0.08
    return (x * gain + bias).clamp(0.0, 1.0)


# ----------------------------------------------------------------------
# Stage 1: Train Unimodal Backbones (M0_Image, M1_Stats, M1_Temp)
# ----------------------------------------------------------------------
def train_image_backbone(
    images_u8: np.ndarray,
    y_all: np.ndarray,
    tr_idx: list[int],
    va_idx: list[int],
    classes: list[str],
    seed: int,
    device: torch.device,
    epochs: int = 26,
    batch_size: int = 96,
) -> tuple[ImageBackbone, float]:
    seed_everything(seed)
    num_classes = len(classes)
    model = ImageBackbone(num_classes=num_classes, feat_dim=128, pretrained=True).to(device)
    weights = compute_class_weights(y_all[tr_idx], num_classes, device)
    criterion = nn.CrossEntropyLoss(weight=weights, label_smoothing=0.03)

    # Differential LR: gentler on pretrained MobileNet blocks, faster on projection + head
    backbone_params = [p for n, p in model.named_parameters() if p.requires_grad and "features" in n]
    head_params = [p for n, p in model.named_parameters() if p.requires_grad and "features" not in n]
    optimizer = torch.optim.AdamW(
        [{"params": backbone_params, "lr": 3e-4}, {"params": head_params, "lr": 1e-3}],
        weight_decay=1e-4,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")

    tr_ds = TensorDataset(torch.from_numpy(images_u8[tr_idx]), torch.from_numpy(y_all[tr_idx]))
    va_ds = TensorDataset(torch.from_numpy(images_u8[va_idx]), torch.from_numpy(y_all[va_idx]))
    tr_loader = DataLoader(tr_ds, batch_size=batch_size, shuffle=True, drop_last=False)
    va_loader = DataLoader(va_ds, batch_size=128, shuffle=False)

    best_f1 = -1.0
    best_state = None
    patience, wait = 7, 0

    for ep in range(1, epochs + 1):
        model.train()
        for xb_u8, yb in tr_loader:
            xb_01 = xb_u8.to(device, non_blocking=True).float().div_(255.0)
            yb = yb.to(device, non_blocking=True)
            xb_aug = normalize_imagenet(augment_images_gpu(xb_01))
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
                _, logits = model(xb_aug)
                loss = criterion(logits, yb)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        scheduler.step()

        # Validation
        model.eval()
        val_logits, val_y = [], []
        with torch.no_grad():
            for xb_u8, yb in va_loader:
                xb_norm = normalize_imagenet(xb_u8.to(device).float().div_(255.0))
                with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
                    _, lg = model(xb_norm)
                val_logits.append(lg.float().cpu().numpy())
                val_y.append(yb.numpy())
        m = compute_classification_metrics(np.concatenate(val_logits), np.concatenate(val_y), classes)
        if m["macro_f1"] > best_f1:
            best_f1 = m["macro_f1"]
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            wait = 0
        else:
            wait += 1
            if wait >= patience:
                break

    model.load_state_dict(best_state)
    model.eval()
    # Fit post-hoc temperature on validation logits
    val_logits_t, val_y_t = [], []
    with torch.no_grad():
        for xb_u8, yb in va_loader:
            xb_norm = normalize_imagenet(xb_u8.to(device).float().div_(255.0))
            _, lg = model(xb_norm)
            val_logits_t.append(lg.float())
            val_y_t.append(yb.to(device))
    temp = fit_temperature(torch.cat(val_logits_t, dim=0), torch.cat(val_y_t, dim=0))
    return model, temp


def train_iot_model(
    kind: str,
    x_all: np.ndarray,
    y_all: np.ndarray,
    tr_idx: list[int],
    va_idx: list[int],
    classes: list[str],
    seed: int,
    device: torch.device,
    epochs: int = 45,
    batch_size: int = 128,
) -> tuple[nn.Module, float]:
    seed_everything(seed)
    num_classes = len(classes)
    if kind == "stats":
        model: nn.Module = StaticIoTMLP(in_dim=x_all.shape[1], num_classes=num_classes, feat_dim=128).to(device)
    elif kind == "temporal":
        model = TemporalIoTBackbone(in_channels=x_all.shape[2], num_classes=num_classes, feat_dim=128).to(device)
    else:
        raise ValueError(kind)

    weights = compute_class_weights(y_all[tr_idx], num_classes, device)
    criterion = nn.CrossEntropyLoss(weight=weights, label_smoothing=0.03)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=2e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)

    tr_ds = TensorDataset(torch.from_numpy(x_all[tr_idx]), torch.from_numpy(y_all[tr_idx]))
    va_ds = TensorDataset(torch.from_numpy(x_all[va_idx]), torch.from_numpy(y_all[va_idx]))
    tr_loader = DataLoader(tr_ds, batch_size=batch_size, shuffle=True)
    va_loader = DataLoader(va_ds, batch_size=256, shuffle=False)

    best_f1 = -1.0
    best_state = None
    patience, wait = 10, 0

    for ep in range(1, epochs + 1):
        model.train()
        for xb, yb in tr_loader:
            xb = xb.to(device)
            yb = yb.to(device)
            if kind == "temporal":
                # Mild clean sensor jitter during training to prevent session overfitting
                valid = xb[:, :, 12:13]
                xb_in = xb.clone()
                xb_in[:, :, :12] = (xb[:, :, :12] + 0.05 * torch.randn_like(xb[:, :, :12])) * valid
            else:
                xb_in = xb + 0.05 * torch.randn_like(xb)
            optimizer.zero_grad(set_to_none=True)
            _, logits = model(xb_in)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()
        scheduler.step()

        model.eval()
        val_logits, val_y = [], []
        with torch.no_grad():
            for xb, yb in va_loader:
                _, lg = model(xb.to(device))
                val_logits.append(lg.cpu().numpy())
                val_y.append(yb.numpy())
        m = compute_classification_metrics(np.concatenate(val_logits), np.concatenate(val_y), classes)
        if m["macro_f1"] > best_f1:
            best_f1 = m["macro_f1"]
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            wait = 0
        else:
            wait += 1
            if wait >= patience:
                break

    model.load_state_dict(best_state)
    model.eval()
    val_logits_t, val_y_t = [], []
    with torch.no_grad():
        for xb, yb in va_loader:
            _, lg = model(xb.to(device))
            val_logits_t.append(lg)
            val_y_t.append(yb.to(device))
    temp = fit_temperature(torch.cat(val_logits_t, dim=0), torch.cat(val_y_t, dim=0))
    return model, temp


# ----------------------------------------------------------------------
# Helper: Extract Real Input-Space Representations & Health Stats
# ----------------------------------------------------------------------
@torch.no_grad()
def extract_multimodal_pass(
    img_model: ImageBackbone,
    iot_model: TemporalIoTBackbone,
    images_u8: np.ndarray,
    seq_std: np.ndarray,
    y: np.ndarray,
    indices: list[int],
    device: torch.device,
    img_corr: str = "clean",
    img_sev: int = 0,
    iot_corr: str = "clean",
    iot_sev: int = 0,
    present_mode: str = "both",  # 'both', 'missing_iot', 'missing_img'
    corr_seed: int = 42,
    batch_size: int = 128,
) -> dict[str, torch.Tensor]:
    img_model.eval()
    iot_model.eval()
    gen = torch.Generator(device=device).manual_seed(corr_seed)

    ds = TensorDataset(
        torch.from_numpy(images_u8[indices]),
        torch.from_numpy(seq_std[indices]),
        torch.from_numpy(y[indices]),
    )
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False)

    z_imgs, lg_imgs, q_imgs = [], [], []
    z_iots, lg_iots, q_iots = [], [], []
    pmasks, ys = [], []

    for xb_u8, sb, yb in loader:
        B = xb_u8.shape[0]
        img_01 = xb_u8.to(device).float().div_(255.0)
        seq_b = sb.to(device)

        if present_mode == "missing_img":
            img_c = torch.zeros_like(img_01)
            seq_c = apply_iot_corruption(seq_b, iot_corr, iot_sev, gen)
            pm = img_01.new_tensor([[0.0, 1.0]]).expand(B, 2).clone()
        elif present_mode == "missing_iot":
            img_c = apply_image_corruption(img_01, img_corr, img_sev, gen)
            seq_c = torch.zeros_like(seq_b)
            pm = img_01.new_tensor([[1.0, 0.0]]).expand(B, 2).clone()
        else:
            img_c = apply_image_corruption(img_01, img_corr, img_sev, gen)
            seq_c = apply_iot_corruption(seq_b, iot_corr, iot_sev, gen)
            pm = img_01.new_tensor([[1.0, 1.0]]).expand(B, 2).clone()

        qi = compute_image_health(img_c)
        qt = compute_iot_health(seq_c)
        with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
            zi, lgi = img_model(normalize_imagenet(img_c))
        zt, lgt = iot_model(seq_c)

        # When a stream is unplugged, zero its latent vector too (simulating zero-fill naive behavior)
        if present_mode == "missing_img":
            zi = torch.zeros_like(zi)
        elif present_mode == "missing_iot":
            zt = torch.zeros_like(zt)

        z_imgs.append(zi.float().cpu())
        lg_imgs.append(lgi.float().cpu())
        q_imgs.append(qi.float().cpu())
        z_iots.append(zt.float().cpu())
        lg_iots.append(lgt.float().cpu())
        q_iots.append(qt.float().cpu())
        pmasks.append(pm.float().cpu())
        ys.append(yb)

    return {
        "z_img": torch.cat(z_imgs, dim=0),
        "lg_img": torch.cat(lg_imgs, dim=0),
        "q_img": torch.cat(q_imgs, dim=0),
        "z_iot": torch.cat(z_iots, dim=0),
        "lg_iot": torch.cat(lg_iots, dim=0),
        "q_iot": torch.cat(q_iots, dim=0),
        "pmask": torch.cat(pmasks, dim=0),
        "y": torch.cat(ys, dim=0),
    }


def build_router_training_bank(
    img_model: ImageBackbone,
    iot_model: TemporalIoTBackbone,
    images_u8: np.ndarray,
    seq_std: np.ndarray,
    y: np.ndarray,
    indices: list[int],
    device: torch.device,
    seed: int,
) -> dict[str, torch.Tensor]:
    """Build seen-only moderate-severity (sev 1..3) + modality-dropout bank.
    NOTE: 'motion_blur', 'overexposure', and ALL 'severity 5' corruptions are
    strictly HELD OUT as unseen test-time stress conditions!
    """
    specs = [
        ("clean", 0, "clean", 0, "both"),               # Clean
        ("clean", 0, "clean", 0, "both"),               # Double-weight clean anchor
        ("gaussian_noise", 2, "clean", 0, "both"),      # Seen image noise (moderate)
        ("defocus_blur", 3, "clean", 0, "both"),        # Seen image blur (moderate)
        ("underexposure", 3, "clean", 0, "both"),       # Seen dark greenhouse
        ("low_contrast", 3, "clean", 0, "both"),        # Seen lens fog
        ("clean", 0, "sensor_noise", 2, "both"),        # Seen sensor noise
        ("clean", 0, "calibration_drift", 3, "both"),   # Seen sensor drift
        ("clean", 0, "channel_dropout", 3, "both"),     # Seen dead channels
        ("clean", 0, "packet_loss_burst", 3, "both"),   # Seen Wi-Fi dropout
        ("clean", 0, "clean", 0, "missing_iot"),        # Unplugged sensor
        ("clean", 0, "clean", 0, "missing_img"),        # Offline camera
        ("gaussian_noise", 3, "sensor_noise", 3, "both"),  # Joint moderate degradation
    ]
    banks = []
    for k, (ic, isev, tc, tsev, pm) in enumerate(specs):
        banks.append(
            extract_multimodal_pass(
                img_model, iot_model, images_u8, seq_std, y, indices, device,
                img_corr=ic, img_sev=isev, iot_corr=tc, iot_sev=tsev,
                present_mode=pm, corr_seed=seed * 100 + k,
            )
        )
    return {key: torch.cat([b[key] for b in banks], dim=0) for key in banks[0]}


# ----------------------------------------------------------------------
# Stage 2: Train Standard Fusion Heads & Proposed FTRM-Net
# ----------------------------------------------------------------------
def train_standard_fusion(
    kind: str,
    train_pack: dict[str, torch.Tensor],
    val_pack: dict[str, torch.Tensor],
    classes: list[str],
    seed: int,
    device: torch.device,
    epochs: int = 45,
    batch_size: int = 256,
) -> tuple[StandardFusionHead, float]:
    seed_everything(seed)
    num_classes = len(classes)
    model = StandardFusionHead(kind=kind, feat_dim=128, num_classes=num_classes).to(device)
    weights = compute_class_weights(train_pack["y"].numpy(), num_classes, device)
    criterion = nn.CrossEntropyLoss(weight=weights, label_smoothing=0.02)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=2e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)

    tr_ds = TensorDataset(train_pack["z_img"], train_pack["z_iot"], train_pack["y"])
    tr_loader = DataLoader(tr_ds, batch_size=batch_size, shuffle=True)

    best_f1 = -1.0
    best_state = None
    z_img_va = val_pack["z_img"].to(device)
    z_iot_va = val_pack["z_iot"].to(device)
    y_va_np = val_pack["y"].numpy()

    for ep in range(1, epochs + 1):
        model.train()
        for zi, zt, yb in tr_loader:
            optimizer.zero_grad(set_to_none=True)
            logits = model(zi.to(device), zt.to(device))
            loss = criterion(logits, yb.to(device))
            loss.backward()
            optimizer.step()
        scheduler.step()

        model.eval()
        with torch.no_grad():
            lg_va = model(z_img_va, z_iot_va).cpu().numpy()
        m = compute_classification_metrics(lg_va, y_va_np, classes)
        if m["macro_f1"] > best_f1:
            best_f1 = m["macro_f1"]
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        lg_va_t = model(z_img_va, z_iot_va)
    temp = fit_temperature(lg_va_t, val_pack["y"].to(device))
    return model, temp


def train_ftrm_router(
    clean_train_pack: dict[str, torch.Tensor],
    corr_train_bank: dict[str, torch.Tensor],
    clean_val_pack: dict[str, torch.Tensor],
    corr_val_bank: dict[str, torch.Tensor],
    temp_img: float,
    temp_iot: float,
    classes: list[str],
    seed: int,
    device: torch.device,
    epochs: int = 40,
    batch_size: int = 256,
) -> FTRMRouter:
    seed_everything(seed)
    num_classes = len(classes)
    model = FTRMRouter(feat_dim=128, num_classes=num_classes, health_dim=5).to(device)

    # Set clean-train health normalization & unimodal temperature buffers
    with torch.no_grad():
        model.q_img_mean.copy_(clean_train_pack["q_img"].mean(dim=0, keepdim=True).to(device))
        model.q_img_std.copy_(clean_train_pack["q_img"].std(dim=0, keepdim=True).clamp_min(1e-3).to(device))
        model.q_iot_mean.copy_(clean_train_pack["q_iot"].mean(dim=0, keepdim=True).to(device))
        model.q_iot_std.copy_(clean_train_pack["q_iot"].std(dim=0, keepdim=True).clamp_min(1e-3).to(device))
        model.temp_img.fill_(temp_img)
        model.temp_iot.fill_(temp_iot)

    weights = compute_class_weights(clean_train_pack["y"].numpy(), num_classes, device)
    criterion = nn.CrossEntropyLoss(weight=weights, label_smoothing=0.02)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1.2e-3, weight_decay=2e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)

    ds = TensorDataset(
        corr_train_bank["z_img"],
        corr_train_bank["lg_img"],
        corr_train_bank["q_img"],
        corr_train_bank["z_iot"],
        corr_train_bank["lg_iot"],
        corr_train_bank["q_iot"],
        corr_train_bank["pmask"],
        corr_train_bank["y"],
    )
    loader = DataLoader(ds, batch_size=batch_size, shuffle=True)

    best_score = -1.0
    best_state = None

    for ep in range(1, epochs + 1):
        model.train()
        for zi, lgi, qi, zt, lgt, qt, pm, yb in loader:
            zi, lgi, qi = zi.to(device), lgi.to(device), qi.to(device)
            zt, lgt, qt = zt.to(device), lgt.to(device), qt.to(device)
            pm, yb = pm.to(device), yb.to(device)

            optimizer.zero_grad(set_to_none=True)
            out = model(zi, lgi, qi, zt, lgt, qt, pm)
            loss_cls = criterion(out["logits"], yb)

            # Per-sample oracle reliability target when both streams are present
            with torch.no_grad():
                nll_i = F.cross_entropy(lgi / max(temp_img, 0.05), yb, reduction="none")
                nll_t = F.cross_entropy(lgt / max(temp_iot, 0.05), yb, reduction="none")
                w_oracle = torch.softmax(torch.stack([-nll_i / 0.75, -nll_t / 0.75], dim=1), dim=1)

            both_mask = (pm[:, 0] > 0.5) & (pm[:, 1] > 0.5)
            if both_mask.any():
                w_pred = out["weights"][both_mask].clamp_min(1e-6)
                w_targ = w_oracle[both_mask]
                loss_rel = (w_targ * (w_targ.clamp_min(1e-6).log() - w_pred.log())).sum(dim=1).mean()
            else:
                loss_rel = loss_cls.new_zeros(())

            loss = loss_cls + 0.55 * loss_rel
            loss.backward()
            optimizer.step()
        scheduler.step()

        # Select checkpoint by balanced clean + validation-stress Macro-F1
        model.eval()
        with torch.no_grad():
            o_clean = model(
                clean_val_pack["z_img"].to(device), clean_val_pack["lg_img"].to(device),
                clean_val_pack["q_img"].to(device), clean_val_pack["z_iot"].to(device),
                clean_val_pack["lg_iot"].to(device), clean_val_pack["q_iot"].to(device),
                clean_val_pack["pmask"].to(device),
            )
            o_corr = model(
                corr_val_bank["z_img"].to(device), corr_val_bank["lg_img"].to(device),
                corr_val_bank["q_img"].to(device), corr_val_bank["z_iot"].to(device),
                corr_val_bank["lg_iot"].to(device), corr_val_bank["q_iot"].to(device),
                corr_val_bank["pmask"].to(device),
            )
        m_clean = compute_classification_metrics(o_clean["logits"].cpu().numpy(), clean_val_pack["y"].numpy(), classes)
        m_corr = compute_classification_metrics(o_corr["logits"].cpu().numpy(), corr_val_bank["y"].numpy(), classes)
        score = 0.5 * m_clean["macro_f1"] + 0.5 * m_corr["macro_f1"]
        if score > best_score:
            best_score = score
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        o_val = model(
            clean_val_pack["z_img"].to(device), clean_val_pack["lg_img"].to(device),
            clean_val_pack["q_img"].to(device), clean_val_pack["z_iot"].to(device),
            clean_val_pack["lg_iot"].to(device), clean_val_pack["q_iot"].to(device),
            clean_val_pack["pmask"].to(device),
        )
    temp_final = fit_temperature(o_val["logits"], clean_val_pack["y"].to(device))
    model.temp_final.fill_(temp_final)
    return model


# ----------------------------------------------------------------------
# Evaluation Harness Across All Test Scenarios
# ----------------------------------------------------------------------
TEST_SCENARIOS = [
    # (scenario_name, category, seen_in_training, img_corr, img_sev, iot_corr, iot_sev, present_mode)
    ("clean", "clean", True, "clean", 0, "clean", 0, "both"),
    # Missing-modality agility
    ("missing_iot_unplugged", "missing_modality", True, "clean", 0, "clean", 0, "missing_iot"),
    ("missing_img_offline", "missing_modality", True, "clean", 0, "clean", 0, "missing_img"),
    # Seen camera corruptions (moderate sev 3 & UNSEEN extreme sev 5)
    ("img_defocus_blur_sev3", "image_corrupted", True, "defocus_blur", 3, "clean", 0, "both"),
    ("img_defocus_blur_sev5", "image_corrupted_unseen_sev", False, "defocus_blur", 5, "clean", 0, "both"),
    ("img_gaussian_noise_sev3", "image_corrupted", True, "gaussian_noise", 3, "clean", 0, "both"),
    ("img_gaussian_noise_sev5", "image_corrupted_unseen_sev", False, "gaussian_noise", 5, "clean", 0, "both"),
    ("img_underexposure_sev3", "image_corrupted", True, "underexposure", 3, "clean", 0, "both"),
    ("img_low_contrast_sev5", "image_corrupted_unseen_sev", False, "low_contrast", 5, "clean", 0, "both"),
    # Completely UNSEEN camera corruption types (never shown during router training!)
    ("img_motion_blur_sev3_UNSEEN", "image_corrupted_unseen_type", False, "motion_blur", 3, "clean", 0, "both"),
    ("img_motion_blur_sev5_UNSEEN", "image_corrupted_unseen_type", False, "motion_blur", 5, "clean", 0, "both"),
    ("img_overexposure_sev4_UNSEEN", "image_corrupted_unseen_type", False, "overexposure", 4, "clean", 0, "both"),
    # Sensor corruptions (moderate sev 3 & UNSEEN extreme sev 5)
    ("iot_calibration_drift_sev3", "iot_corrupted", True, "clean", 0, "calibration_drift", 3, "both"),
    ("iot_calibration_drift_sev5", "iot_corrupted_unseen_sev", False, "clean", 0, "calibration_drift", 5, "both"),
    ("iot_sensor_noise_sev3", "iot_corrupted", True, "clean", 0, "sensor_noise", 3, "both"),
    ("iot_sensor_noise_sev5", "iot_corrupted_unseen_sev", False, "clean", 0, "sensor_noise", 5, "both"),
    ("iot_channel_dropout_sev5", "iot_corrupted_unseen_sev", False, "clean", 0, "channel_dropout", 5, "both"),
    ("iot_packet_loss_sev5", "iot_corrupted_unseen_sev", False, "clean", 0, "packet_loss_burst", 5, "both"),
    # Joint simultaneous dual-modality failures
    ("joint_noise_sev3", "both_corrupted", True, "gaussian_noise", 3, "sensor_noise", 3, "both"),
    ("joint_blur_drift_sev3_UNSEEN", "both_corrupted_unseen", False, "defocus_blur", 3, "calibration_drift", 3, "both"),
    ("joint_blur_drift_sev5_EXTREME", "both_corrupted_unseen", False, "defocus_blur", 5, "calibration_drift", 5, "both"),
]


def run_regime_seed(
    regime: str,
    seed: int,
    cache: dict[str, np.ndarray],
    device: torch.device,
    full_suite: bool = True,
) -> tuple[list[dict], list[dict]]:
    t0 = time.perf_counter()
    split = json.loads((SPLITS_DIR / f"{regime}_seed{seed}.json").read_text())
    classes: list[str] = split["classes"]
    cls_to_idx = {c: i for i, c in enumerate(classes)}

    labels_str = cache["labels"]
    y_all = np.array([cls_to_idx.get(str(lbl), -1) for lbl in labels_str], dtype=np.int64)
    images_u8 = cache["images_u8"]
    tr_idx = split["train_master_idx"]
    va_idx = split["val_master_idx"]
    te_idx = split["test_master_idx"]

    seq_std, _, _ = standardize_iot_seq(cache["iot_seq"], tr_idx)
    stats_std, _, _ = standardize_iot_stats(cache["iot_stats"], tr_idx)

    print(f"\n==================== [{regime} | seed={seed}] ====================")
    # 1. Train (or reuse saved) M0_Image Unimodal Backbone
    ckpt_sub = CKPT_DIR / f"{regime}_seed{seed}"
    ckpt_sub.mkdir(parents=True, exist_ok=True)
    m0_ckpt = ckpt_sub / "m0_image.pt"
    if m0_ckpt.exists():
        print("  [1/4] Loading cached M0_Image (MobileNetV3-Large) checkpoint ...")
        img_model = ImageBackbone(num_classes=len(classes), feat_dim=128, pretrained=False).to(device)
        img_model.load_state_dict(torch.load(m0_ckpt, map_location=device))
        img_model.eval()
        va_ds = TensorDataset(torch.from_numpy(images_u8[va_idx]), torch.from_numpy(y_all[va_idx]))
        va_loader = DataLoader(va_ds, batch_size=128, shuffle=False)
        val_logits_t, val_y_t = [], []
        with torch.no_grad():
            for xb_u8, yb in va_loader:
                xb_norm = normalize_imagenet(xb_u8.to(device).float().div_(255.0))
                _, lg = img_model(xb_norm)
                val_logits_t.append(lg.float())
                val_y_t.append(yb.to(device))
        temp_img = fit_temperature(torch.cat(val_logits_t, dim=0), torch.cat(val_y_t, dim=0))
    else:
        print("  [1/4] Training M0_Image (MobileNetV3-Large) ...")
        img_model, temp_img = train_image_backbone(images_u8, y_all, tr_idx, va_idx, classes, seed, device)
        torch.save(img_model.state_dict(), m0_ckpt)

    print("  [2/4] Training M1_Stats (72D Static MLP) & M1_Temp (Chronological TCN+BiGRU) ...")
    stats_model, temp_stats = train_iot_model("stats", stats_std, y_all, tr_idx, va_idx, classes, seed, device)
    iot_model, temp_iot = train_iot_model("temporal", seq_std, y_all, tr_idx, va_idx, classes, seed, device)

    # Evaluate M1_Stats on clean test right away
    with torch.no_grad():
        _, lg_stats_te = stats_model(torch.from_numpy(stats_std[te_idx]).to(device))
    m_stats_clean = compute_classification_metrics(
        lg_stats_te.cpu().numpy(), y_all[te_idx], classes, temperature=temp_stats
    )

    # Extract clean train/val/test multimodal packs
    clean_tr = extract_multimodal_pass(img_model, iot_model, images_u8, seq_std, y_all, tr_idx, device)
    clean_va = extract_multimodal_pass(img_model, iot_model, images_u8, seq_std, y_all, va_idx, device)

    # 2. Train Clean Fusion Baselines
    print("  [3/4] Training Standard Fusion Baselines (Concat, Gated, FiLM, CrossAttn) ...")
    fusion_models: dict[str, tuple[StandardFusionHead, float]] = {}
    head_list = ("concat", "gated", "film", "cross_attn") if full_suite else ("concat", "film")
    for hkind in head_list:
        fusion_models[f"E2_{hkind}"] = train_standard_fusion(hkind, clean_tr, clean_va, classes, seed, device)

    ablation_gated_corr = None
    ftrm_model = None
    if full_suite:
        print("  [4/4] Building Seen-Corruption Bank & Training Ablation_Gated_CorrAug + Proposed_FTRM_Net ...")
        corr_tr_bank = build_router_training_bank(img_model, iot_model, images_u8, seq_std, y_all, tr_idx, device, seed)
        corr_va_bank = build_router_training_bank(img_model, iot_model, images_u8, seq_std, y_all, va_idx, device, seed + 7)

        ablation_gated_corr = train_standard_fusion("gated", corr_tr_bank, clean_va, classes, seed, device)
        ftrm_model = train_ftrm_router(
            clean_tr, corr_tr_bank, clean_va, corr_va_bank,
            temp_img, temp_iot, classes, seed, device,
        )

        # Save seed checkpoints locally
        ckpt_sub = CKPT_DIR / f"{regime}_seed{seed}"
        ckpt_sub.mkdir(parents=True, exist_ok=True)
        torch.save(img_model.state_dict(), ckpt_sub / "m0_image.pt")
        torch.save(iot_model.state_dict(), ckpt_sub / "m1_temp.pt")
        torch.save(ftrm_model.state_dict(), ckpt_sub / "ftrm_router.pt")

    # 3. Evaluate Scenarios
    scenarios = TEST_SCENARIOS if full_suite else [TEST_SCENARIOS[0]]
    metric_rows: list[dict] = []
    routing_rows: list[dict] = []

    # Record M1_Stats on clean
    metric_rows.append({
        "regime": regime, "seed": seed, "model": "M1_Stats_IoT",
        "scenario": "clean", "category": "clean", "seen_in_training": True,
        **m_stats_clean,
    })

    for sc_name, sc_cat, sc_seen, ic, isev, tc, tsev, pmode in scenarios:
        pack = extract_multimodal_pass(
            img_model, iot_model, images_u8, seq_std, y_all, te_idx, device,
            img_corr=ic, img_sev=isev, iot_corr=tc, iot_sev=tsev,
            present_mode=pmode, corr_seed=seed * 1000 + 17,
        )
        y_te = pack["y"].numpy()

        # Unimodal M0_Image (note: if camera is offline, logits are uniform zeros -> chance)
        lg_i = pack["lg_img"].numpy() if pmode != "missing_img" else np.zeros_like(pack["lg_img"].numpy())
        m_i = compute_classification_metrics(lg_i, y_te, classes, temperature=temp_img)
        metric_rows.append({
            "regime": regime, "seed": seed, "model": "M0_Image",
            "scenario": sc_name, "category": sc_cat, "seen_in_training": sc_seen, **m_i,
        })

        # Unimodal M1_Temp
        lg_t = pack["lg_iot"].numpy() if pmode != "missing_iot" else np.zeros_like(pack["lg_iot"].numpy())
        m_t = compute_classification_metrics(lg_t, y_te, classes, temperature=temp_iot)
        metric_rows.append({
            "regime": regime, "seed": seed, "model": "M1_Temp_IoT",
            "scenario": sc_name, "category": sc_cat, "seen_in_training": sc_seen, **m_t,
        })

        # Standard Fusion Heads
        zi_d = pack["z_img"].to(device)
        zt_d = pack["z_iot"].to(device)
        for mname, (fhead, ftemp) in fusion_models.items():
            with torch.no_grad():
                lg_f = fhead(zi_d, zt_d).cpu().numpy()
            mf = compute_classification_metrics(lg_f, y_te, classes, temperature=ftemp)
            metric_rows.append({
                "regime": regime, "seed": seed, "model": mname,
                "scenario": sc_name, "category": sc_cat, "seen_in_training": sc_seen, **mf,
            })

        # Ablation: Gated + CorrAug
        if ablation_gated_corr is not None:
            ghead, gtemp = ablation_gated_corr
            with torch.no_grad():
                lg_g = ghead(zi_d, zt_d).cpu().numpy()
            mg = compute_classification_metrics(lg_g, y_te, classes, temperature=gtemp)
            metric_rows.append({
                "regime": regime, "seed": seed, "model": "Ablation_Gated_CorrAug",
                "scenario": sc_name, "category": sc_cat, "seen_in_training": sc_seen, **mg,
            })

        # Proposed FTRM-Net
        if ftrm_model is not None:
            with torch.no_grad():
                out = ftrm_model(
                    zi_d, pack["lg_img"].to(device), pack["q_img"].to(device),
                    zt_d, pack["lg_iot"].to(device), pack["q_iot"].to(device),
                    pack["pmask"].to(device),
                )
            lg_p = out["logits"].cpu().numpy()
            unc_p = out["uncertainty"].cpu().numpy()
            w_p = out["weights"].cpu().numpy()
            mp = compute_classification_metrics(
                lg_p, y_te, classes,
                temperature=float(ftrm_model.temp_final.item()),
                uncertainty=unc_p,
            )
            metric_rows.append({
                "regime": regime, "seed": seed, "model": "Proposed_FTRM_Net",
                "scenario": sc_name, "category": sc_cat, "seen_in_training": sc_seen, **mp,
            })
            routing_rows.append({
                "regime": regime,
                "seed": seed,
                "scenario": sc_name,
                "category": sc_cat,
                "mean_w_img": float(w_p[:, 0].mean()),
                "std_w_img": float(w_p[:, 0].std()),
                "mean_w_iot": float(w_p[:, 1].mean()),
                "mean_uncertainty": float(unc_p.mean()),
                "p90_uncertainty": float(np.quantile(unc_p, 0.90)),
            })

    clean_rows = [r for r in metric_rows if r["scenario"] == "clean"]
    print(f"  Completed [{regime} | seed={seed}] in {time.perf_counter() - t0:.1f}s. Clean Macro-F1:")
    for r in clean_rows:
        print(f"    {r['model']:24s}: Acc={r['accuracy']:.4f}  MacroF1={r['macro_f1']:.4f}  ECE={r['ece']:.4f}")

    return metric_rows, routing_rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 123, 999])
    args = parser.parse_args()

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    CKPT_DIR.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running benchmark on device={device} ({torch.cuda.get_device_name(0) if device.type == 'cuda' else 'CPU'})")

    raw_cache = np.load(CACHE_NPZ, allow_pickle=True)
    cache = {k: raw_cache[k] for k in raw_cache.files}

    all_metrics: list[dict] = []
    all_routing: list[dict] = []

    # 1. Leakage Audit Control: Random 19-class split (clean metrics only across 3 seeds)
    for seed in args.seeds:
        m_rows, _ = run_regime_seed("random_19cls", seed, cache, device, full_suite=False)
        all_metrics.extend(m_rows)

    # 2. Primary Benchmark: Exact-Session-Disjoint 19-class split (full 21-scenario suite x 3 seeds)
    for seed in args.seeds:
        m_rows, r_rows = run_regime_seed("session_disjoint_19cls", seed, cache, device, full_suite=True)
        all_metrics.extend(m_rows)
        all_routing.extend(r_rows)

    # 3. Strictest Zero-Window-Overlap Benchmark: Physical-Episode-Disjoint split (full suite x 3 seeds)
    for seed in args.seeds:
        m_rows, r_rows = run_regime_seed("episode_disjoint_strict", seed, cache, device, full_suite=True)
        all_metrics.extend(m_rows)
        all_routing.extend(r_rows)

    df_m = pd.DataFrame(all_metrics)
    df_r = pd.DataFrame(all_routing)
    df_m.to_csv(RESULTS_DIR / "metrics/fault_tolerance_benchmark.csv", index=False)
    df_r.to_csv(RESULTS_DIR / "metrics/ftrm_routing_weights.csv", index=False)

    # Aggregate mean +/- std across seeds
    agg = (
        df_m.groupby(["regime", "category", "scenario", "model"], as_index=False)
        .agg(
            accuracy_mean=("accuracy", "mean"),
            accuracy_std=("accuracy", "std"),
            macro_f1_mean=("macro_f1", "mean"),
            macro_f1_std=("macro_f1", "std"),
            early_recall_mean=("early_stage_recall", "mean"),
            severe_recall_mean=("severe_stage_recall", "mean"),
            ece_mean=("ece", "mean"),
            aurc_mean=("aurc", "mean"),
            sel_acc_80_mean=("selective_acc_80cov", "mean"),
        )
    )
    agg.to_csv(RESULTS_DIR / "summary_mean_std.csv", index=False)
    print(f"\nSaved complete benchmark results to {RESULTS_DIR}")


if __name__ == "__main__":
    main()

