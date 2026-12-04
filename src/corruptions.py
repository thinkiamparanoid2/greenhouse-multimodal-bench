"""Real input-space field corruptions (image + chronological IoT) and fast
GPU modality-health descriptors for Fault-Tolerant Multimodal Diagnosis.
"""
from __future__ import annotations

import math
import torch
import torch.nn.functional as F

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def normalize_imagenet(img_01: torch.Tensor) -> torch.Tensor:
    mean = img_01.new_tensor(IMAGENET_MEAN).view(1, 3, 1, 1)
    std = img_01.new_tensor(IMAGENET_STD).view(1, 3, 1, 1)
    return (img_01 - mean) / std


def _gaussian_kernel2d(ksize: int, sigma: float, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    coords = torch.arange(ksize, device=device, dtype=dtype) - (ksize - 1) / 2.0
    g = torch.exp(-(coords ** 2) / (2.0 * sigma ** 2))
    g = g / g.sum()
    k2d = torch.outer(g, g)
    return k2d.view(1, 1, ksize, ksize).repeat(3, 1, 1, 1)


def apply_image_corruption(
    img_01: torch.Tensor,
    kind: str,
    severity: int,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Apply realistic field camera degradation to [B, 3, H, W] float tensor in [0, 1]."""
    if kind in ("clean", "", None) or severity <= 0:
        return img_01
    s = max(1, min(5, int(severity)))

    if kind == "gaussian_noise":
        sigmas = (0.06, 0.12, 0.20, 0.30, 0.42)
        noise = torch.randn(img_01.shape, generator=generator, device=img_01.device, dtype=img_01.dtype)
        return (img_01 + sigmas[s - 1] * noise).clamp(0.0, 1.0)

    if kind == "defocus_blur":
        params = ((5, 1.2), (9, 2.2), (13, 3.5), (17, 5.0), (23, 7.0))
        ksize, sigma = params[s - 1]
        kernel = _gaussian_kernel2d(ksize, sigma, img_01.device, img_01.dtype)
        pad = ksize // 2
        padded = F.pad(img_01, (pad, pad, pad, pad), mode="reflect")
        return F.conv2d(padded, kernel, groups=3).clamp(0.0, 1.0)

    if kind == "motion_blur":
        ksizes = (7, 11, 17, 23, 31)
        k = ksizes[s - 1]
        kernel = torch.zeros((3, 1, k, k), device=img_01.device, dtype=img_01.dtype)
        mid = k // 2
        kernel[:, 0, mid, :] = 1.0 / k
        pad = k // 2
        padded = F.pad(img_01, (pad, pad, pad, pad), mode="reflect")
        return F.conv2d(padded, kernel, groups=3).clamp(0.0, 1.0)

    if kind == "underexposure":
        # Dusk / shade / underexposed greenhouse camera
        scales = (0.70, 0.50, 0.32, 0.18, 0.08)
        gammas = (1.2, 1.5, 1.9, 2.4, 3.0)
        return (img_01.clamp(1e-6, 1.0).pow(gammas[s - 1]) * scales[s - 1]).clamp(0.0, 1.0)

    if kind == "overexposure":
        gains = (1.35, 1.75, 2.30, 3.10, 4.20)
        biases = (0.05, 0.12, 0.22, 0.35, 0.50)
        return (img_01 * gains[s - 1] + biases[s - 1]).clamp(0.0, 1.0)

    if kind == "low_contrast":
        # Condensation / fog on greenhouse lens dome
        alphas = (0.60, 0.40, 0.24, 0.13, 0.06)
        mean = img_01.mean(dim=(2, 3), keepdim=True)
        return (alphas[s - 1] * img_01 + (1.0 - alphas[s - 1]) * mean).clamp(0.0, 1.0)

    raise ValueError(f"Unknown image corruption: {kind}")


def apply_iot_corruption(
    seq_std: torch.Tensor,
    kind: str,
    severity: int,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Apply realistic greenhouse sensor degradation to standardized [B, T, 13] tensor.
    Channels 0..11 are standardized physical measurements; channel 12 is valid_step in {0, 1}.
    """
    if kind in ("clean", "", None) or severity <= 0:
        return seq_std
    s = max(1, min(5, int(severity)))
    out = seq_std.clone()
    vals = out[:, :, :12]
    valid = out[:, :, 12:13]

    if kind == "sensor_noise":
        sigmas = (0.35, 0.75, 1.30, 2.10, 3.20)
        noise = torch.randn(vals.shape, generator=generator, device=vals.device, dtype=vals.dtype)
        out[:, :, :12] = (vals + sigmas[s - 1] * noise) * valid
        return out

    if kind == "calibration_drift":
        # Systematic sensor offset (uncalibrated probe / aging drift in std units)
        offsets = (0.60, 1.25, 2.10, 3.20, 4.50)
        # Alternating sign pattern across temp / RH / dew / derived channels
        pattern = vals.new_tensor([1.0, 1.0, 1.0, -0.9, -0.9, -0.9, 0.8, 0.8, 0.8, 1.1, 0.7, 0.5])
        out[:, :, :12] = (vals + offsets[s - 1] * pattern.view(1, 1, 12)) * valid
        return out

    if kind == "channel_dropout":
        drop_probs = (0.20, 0.40, 0.60, 0.75, 0.90)
        p = drop_probs[s - 1]
        keep = (torch.rand((vals.shape[0], 1, 12), generator=generator, device=vals.device) >= p).to(vals.dtype)
        out[:, :, :12] = vals * keep
        return out

    if kind == "packet_loss_burst":
        # Contiguous Wi-Fi / LoRa telemetry blackout over a fraction of the 48h window
        fracs = (0.25, 0.45, 0.65, 0.82, 0.94)
        B, T, _ = out.shape
        win = max(1, int(round(T * fracs[s - 1])))
        # Drop the most recent `win` readings (worst-case pre-diagnosis outage)
        out[:, T - win:, :12] = 0.0
        out[:, T - win:, 12] = 0.0
        return out

    raise ValueError(f"Unknown IoT corruption: {kind}")


def compute_image_health(img_01: torch.Tensor) -> torch.Tensor:
    """Compute 5 fast physics-based image quality descriptors on [B, 3, H, W] in [0, 1]:
      0: log Laplacian variance (focus/sharpness; plunges on blur, rises on noise)
      1: mean luminance (exposure; plunges on darkness, rises on glare)
      2: luminance std (global contrast; plunges on fog/low_contrast)
      3: clipped pixel fraction (<0.02 or >0.98; spikes on under/overexposure & heavy noise)
      4: high-to-mid spatial energy ratio (separates high-freq noise from optical blur)
    """
    gray = 0.299 * img_01[:, 0:1] + 0.587 * img_01[:, 1:2] + 0.114 * img_01[:, 2:3]
    lap_k = gray.new_tensor([[[[0.0, 1.0, 0.0], [1.0, -4.0, 1.0], [0.0, 1.0, 0.0]]]])
    lap = F.conv2d(F.pad(gray, (1, 1, 1, 1), mode="reflect"), lap_k)
    lap_var = torch.log1p(lap.var(dim=(2, 3), unbiased=False) * 100.0)

    lum_mean = gray.mean(dim=(2, 3))
    lum_std = gray.std(dim=(2, 3), unbiased=False)
    clipped = ((gray < 0.02) | (gray > 0.98)).to(gray.dtype).mean(dim=(2, 3))

    # Downsampled gradient vs pixel-level Laplacian separates noise from sharp leaf veins
    gray_low = F.avg_pool2d(gray, kernel_size=4, stride=4)
    dx = (gray_low[:, :, :, 1:] - gray_low[:, :, :, :-1]).abs().mean(dim=(2, 3))
    hf_ratio = lap.abs().mean(dim=(2, 3)) / (dx + 1e-4)

    return torch.cat([lap_var, lum_mean, lum_std, clipped, torch.log1p(hf_ratio)], dim=1)


def compute_iot_health(seq_std: torch.Tensor) -> torch.Tensor:
    """Compute 5 fast sensor-stream health descriptors on standardized [B, T, 13]:
      0: valid timestep fraction
      1: mean |z-score| across valid steps (spikes on drift & noise)
      2: 95th-percentile |z-score| (catches spikes / severe offset)
      3: step-to-step jitter |x_t - x_{t-1}| (spikes on sensor_noise, flat on drift)
      4: dead/zeroed channel fraction (spikes on channel_dropout & missing_iot)
    """
    vals = seq_std[:, :, :12]
    valid = seq_std[:, :, 12:13]
    valid_frac = valid.mean(dim=1)  # [B, 1]
    denom = valid.sum(dim=1).clamp_min(1.0) * 12.0

    abs_z = (vals.abs() * valid).sum(dim=(1, 2), keepdim=False).unsqueeze(1) / denom
    flat_abs = (vals.abs() * valid).reshape(vals.shape[0], -1)
    q95 = torch.quantile(flat_abs, 0.95, dim=1, keepdim=True)

    diff = (vals[:, 1:, :] - vals[:, :-1, :]).abs() * (valid[:, 1:, :] * valid[:, :-1, :])
    jitter = diff.mean(dim=(1, 2)).unsqueeze(1)

    ch_energy = (vals.abs() * valid).mean(dim=1)  # [B, 12]
    dead_frac = (ch_energy < 1e-4).to(vals.dtype).mean(dim=1, keepdim=True)

    return torch.cat([
        valid_frac,
        torch.log1p(abs_z),
        torch.log1p(q95),
        torch.log1p(jitter),
        dead_frac,
    ], dim=1)
