"""Pytest suite verifying FTRMRouter's Exact Unimodal Recovery Theorem,
CleanOnlyOODRouter in-distribution preservation, and physics health monotonicity.
"""
from __future__ import annotations

import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from corruptions import apply_image_corruption, apply_iot_corruption, compute_image_health, compute_iot_health
from models import CleanOnlyOODRouter, FTRMRouter


def test_ftrm_exact_unimodal_recovery() -> None:
    torch.manual_seed(0)
    router = FTRMRouter(feat_dim=128, num_classes=19, health_dim=5).eval()
    router.temp_img.fill_(1.25)
    router.temp_iot.fill_(0.85)

    B = 12
    zi, lgi, qi = torch.randn(B, 128), torch.randn(B, 19), torch.randn(B, 5)
    zt, lgt, qt = torch.randn(B, 128), torch.randn(B, 19), torch.randn(B, 5)

    # Unplugged IoT -> exact calibrated visual logits regardless of corrupted zt/lgt/qt
    pm_cam = torch.tensor([[1.0, 0.0]]).expand(B, 2)
    out_cam = router(zi, lgi, qi, zt * 1e5, lgt * 1e5, qt * 1e5, pm_cam)
    assert (out_cam["logits"] - (lgi / 1.25)).abs().max().item() < 1e-5
    assert (out_cam["weights"][:, 0] - 1.0).abs().max().item() < 1e-6

    # Offline Camera -> exact calibrated IoT logits regardless of corrupted zi/lgi/qi
    pm_iot = torch.tensor([[0.0, 1.0]]).expand(B, 2)
    out_iot = router(zi * 1e5, lgi * 1e5, qi * 1e5, zt, lgt, qt, pm_iot)
    assert (out_iot["logits"] - (lgt / 0.85)).abs().max().item() < 1e-5
    assert (out_iot["weights"][:, 1] - 1.0).abs().max().item() < 1e-6


def test_health_descriptors_detect_blur_and_drift() -> None:
    torch.manual_seed(42)
    sharp = (torch.rand(4, 3, 224, 224) > 0.5).float()
    blurred = apply_image_corruption(sharp, "defocus_blur", 4)
    assert compute_image_health(blurred)[:, 0].mean() < compute_image_health(sharp)[:, 0].mean()

    seq = torch.zeros(4, 288, 13)
    seq[:, :, :12] = torch.randn(4, 288, 12) * 0.2
    seq[:, :, 12] = 1.0
    drifted = apply_iot_corruption(seq, "calibration_drift", 4)
    assert compute_iot_health(drifted)[:, 1].mean() > compute_iot_health(seq)[:, 1].mean()


def test_clean_only_ood_router_in_distribution_preservation() -> None:
    torch.manual_seed(7)
    N = 64
    qi, zi, lgi = torch.randn(N, 5) * 0.1, torch.randn(N, 128) * 0.1, torch.randn(N, 19)
    qt, zt, lgt = torch.randn(N, 5) * 0.1, torch.randn(N, 128) * 0.1, torch.randn(N, 19)
    router = CleanOnlyOODRouter(qi, zi, qt, zt, qi, zi, lgi, qt, zt, lgt, 1.0, 1.0, 1.0)

    # Clean confident sample inside the 95th percentile -> co_clean == 1.0 -> exact FiLM preservation
    confident_lg = torch.zeros(4, 19)
    confident_lg[:, 0] = 12.0
    z_in = torch.ones(4, 128) * (0.1)  # matches training L2 norm ~ sqrt(128)*0.1
    pack = {
        "q_img": qi[:4].mean(dim=0, keepdim=True).expand(4, 5).clone(),
        "z_img": z_in.clone(),
        "lg_img": confident_lg.clone(),
        "q_iot": qt[:4].mean(dim=0, keepdim=True).expand(4, 5).clone(),
        "z_iot": z_in.clone(),
        "lg_iot": confident_lg.clone(),
        "pmask": torch.ones(4, 2),
    }
    film_lg = torch.randn(4, 19)
    lg_out, _, _ = router.predict(pack, film_lg)
    p_expected = torch.softmax(film_lg, dim=1).numpy()
    p_actual = torch.softmax(torch.from_numpy(lg_out), dim=1).numpy()
    assert abs(p_expected - p_actual).max() < 1e-5
