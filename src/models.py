"""Architectures for Clean & Fault-Tolerant Multimodal Crop Disease Diagnosis:
  - M0: ImageBackbone (MobileNetV3-Large, lightweight edge visual encoder)
  - M1-Stats: StaticIoTMLP (72D summary statistics baseline)
  - M1-Temp: TemporalIoTBackbone (Multi-scale dilated 1D-TCN + BiGRU + masked attention)
  - Standard Fusion Heads: Concat, Gated (GMU), FiLM, Cross-Modal Attention
  - Proposed FTRMRouter: Fault-Tolerant Reliability-Routed Multimodal Network with
    Exact Unimodal Recovery under missing/dead modalities + Joint Uncertainty Abstention.
"""
from __future__ import annotations

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import MobileNet_V3_Large_Weights, mobilenet_v3_large


class ImageBackbone(nn.Module):
    """Edge-deployable MobileNetV3-Large visual encoder -> 128D embedding + class logits."""

    def __init__(self, num_classes: int, feat_dim: int = 128, pretrained: bool = True):
        super().__init__()
        weights = MobileNet_V3_Large_Weights.IMAGENET1K_V2 if pretrained else None
        base = mobilenet_v3_large(weights=weights)
        self.features = base.features
        self.avgpool = base.avgpool
        # Freeze early low-level conv blocks [0..8], fine-tune mid/high semantic blocks [9..16]
        for idx, block in enumerate(self.features):
            if idx < 9:
                for p in block.parameters():
                    p.requires_grad = False

        in_ch = base.classifier[0].in_features  # 960
        self.proj = nn.Sequential(
            nn.Linear(in_ch, 256),
            nn.LayerNorm(256),
            nn.Hardswish(),
            nn.Dropout(0.2),
            nn.Linear(256, feat_dim),
            nn.LayerNorm(feat_dim),
        )
        self.head = nn.Linear(feat_dim, num_classes)

    def forward(self, x_norm: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.avgpool(self.features(x_norm)).flatten(1)
        z = self.proj(h)
        return z, self.head(z)


class StaticIoTMLP(nn.Module):
    """M1-Stats baseline: 72D summary statistics -> 128D embedding + class logits."""

    def __init__(self, in_dim: int, num_classes: int, feat_dim: int = 128):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(in_dim, 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Dropout(0.15),
            nn.Linear(128, feat_dim),
            nn.LayerNorm(feat_dim),
            nn.GELU(),
        )
        self.head = nn.Linear(feat_dim, num_classes)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        z = self.encoder(x)
        return z, self.head(z)


class DilatedResBlock1D(nn.Module):
    def __init__(self, channels: int, kernel_size: int = 5, dilation: int = 1, dropout: float = 0.1):
        super().__init__()
        pad = ((kernel_size - 1) * dilation) // 2
        self.net = nn.Sequential(
            nn.Conv1d(channels, channels, kernel_size, padding=pad, dilation=dilation),
            nn.GroupNorm(8, channels),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Conv1d(channels, channels, kernel_size, padding=pad, dilation=dilation),
            nn.GroupNorm(8, channels),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.gelu(x + self.net(x))


class TemporalIoTBackbone(nn.Module):
    """M1-Temp: Multi-scale dilated 1D-TCN (short spikes + 12h overnight humidity plateaus)
    + BiGRU + masked temporal attention + episode-invariant global summary pooling over [B, 288, 13].
    """

    def __init__(self, in_channels: int = 13, num_classes: int = 19, feat_dim: int = 128):
        super().__init__()
        hid = 64
        phys_ch = in_channels - 1  # 12 physical channels
        self.stem = nn.Sequential(
            nn.Conv1d(in_channels, hid, kernel_size=5, padding=2),
            nn.GroupNorm(8, hid),
            nn.GELU(),
        )
        self.tcn = nn.Sequential(
            DilatedResBlock1D(hid, kernel_size=5, dilation=1, dropout=0.15),
            DilatedResBlock1D(hid, kernel_size=5, dilation=3, dropout=0.15),
            DilatedResBlock1D(hid, kernel_size=5, dilation=9, dropout=0.15),
        )
        self.gru = nn.GRU(hid, hid // 2, num_layers=1, batch_first=True, bidirectional=True)
        self.attn_score = nn.Linear(hid, 1)
        # Global valid-masked summary stats [mean, std, min, max, last] over 12 channels = 60D
        self.stat_branch = nn.Sequential(
            nn.Linear(phys_ch * 5, hid),
            nn.LayerNorm(hid),
            nn.GELU(),
            nn.Dropout(0.15),
        )
        self.proj = nn.Sequential(
            nn.Linear(hid * 3, feat_dim),
            nn.LayerNorm(feat_dim),
            nn.GELU(),
            nn.Dropout(0.20),
        )
        self.head = nn.Linear(feat_dim, num_classes)

    def forward(self, seq: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # seq: [B, T, 13], channel 12 is valid_step in {0, 1}
        valid = seq[:, :, 12]  # [B, T]
        vals = seq[:, :, :12]
        v_exp = valid.unsqueeze(-1)  # [B, T, 1]
        denom = v_exp.sum(dim=1).clamp_min(1.0)
        v_mean = (vals * v_exp).sum(dim=1) / denom
        v_var = (((vals - v_mean.unsqueeze(1)) ** 2) * v_exp).sum(dim=1) / denom
        v_std = torch.sqrt(v_var + 1e-6)
        has_valid = valid.sum(dim=1, keepdim=True) > 0.5
        vals_for_max = torch.where(v_exp > 0.5, vals, vals.new_full(vals.shape, -1e4))
        vals_for_min = torch.where(v_exp > 0.5, vals, vals.new_full(vals.shape, 1e4))
        v_max = torch.where(has_valid, vals_for_max.max(dim=1).values, torch.zeros_like(v_mean))
        v_min = torch.where(has_valid, vals_for_min.min(dim=1).values, torch.zeros_like(v_mean))
        v_last = vals[:, -1, :]
        g_stats = self.stat_branch(torch.cat([v_mean, v_std, v_min, v_max, v_last], dim=1))

        x = seq.transpose(1, 2)  # [B, 13, T]
        h = self.tcn(self.stem(x)).transpose(1, 2)  # [B, T, hid]
        h_gru, _ = self.gru(h)
        h = h + h_gru

        scores = self.attn_score(h).squeeze(-1)  # [B, T]
        masked_scores = torch.where(valid > 0.5, scores, scores.new_full(scores.shape, -1e4))
        masked_scores = torch.where(has_valid, masked_scores, torch.zeros_like(masked_scores))
        alpha = torch.softmax(masked_scores, dim=1).unsqueeze(-1)
        pooled = (h * alpha).sum(dim=1)
        last_step = h[:, -1, :]
        z = self.proj(torch.cat([pooled, last_step, g_stats], dim=1))
        return z, self.head(z)


# ----------------------------------------------------------------------
# Standard Baseline Multimodal Fusion Heads
# ----------------------------------------------------------------------
class StandardFusionHead(nn.Module):
    """Unified wrapper for Concat, Gated (GMU), FiLM, and Cross-Attention fusion heads."""

    def __init__(self, kind: str, feat_dim: int, num_classes: int):
        super().__init__()
        self.kind = kind
        if kind == "concat":
            self.net = nn.Sequential(
                nn.Linear(feat_dim * 2, feat_dim),
                nn.LayerNorm(feat_dim),
                nn.GELU(),
                nn.Dropout(0.15),
                nn.Linear(feat_dim, num_classes),
            )
        elif kind == "gated":
            self.hi = nn.Linear(feat_dim, feat_dim)
            self.ht = nn.Linear(feat_dim, feat_dim)
            self.gate = nn.Linear(feat_dim * 2, feat_dim)
            self.norm = nn.LayerNorm(feat_dim)
            self.drop = nn.Dropout(0.15)
            self.out = nn.Linear(feat_dim, num_classes)
        elif kind == "film":
            self.pi = nn.Linear(feat_dim, feat_dim)
            self.film = nn.Linear(feat_dim, feat_dim * 2)
            self.norm = nn.LayerNorm(feat_dim)
            self.drop = nn.Dropout(0.15)
            self.out = nn.Linear(feat_dim, num_classes)
        elif kind == "cross_attn":
            self.pi = nn.Linear(feat_dim, feat_dim)
            self.pt = nn.Linear(feat_dim, feat_dim)
            self.attn = nn.MultiheadAttention(feat_dim, num_heads=4, dropout=0.1, batch_first=True)
            self.norm = nn.LayerNorm(feat_dim)
            self.drop = nn.Dropout(0.15)
            self.out = nn.Linear(feat_dim, num_classes)
        else:
            raise ValueError(f"Unknown fusion head: {kind}")

    def forward(self, z_img: torch.Tensor, z_iot: torch.Tensor) -> torch.Tensor:
        if self.kind == "concat":
            return self.net(torch.cat([z_img, z_iot], dim=1))
        if self.kind == "gated":
            hi = torch.tanh(self.hi(z_img))
            ht = torch.tanh(self.ht(z_iot))
            g = torch.sigmoid(self.gate(torch.cat([z_img, z_iot], dim=1)))
            return self.out(self.drop(self.norm(g * hi + (1.0 - g) * ht)))
        if self.kind == "film":
            gamma, beta = self.film(z_iot).chunk(2, dim=1)
            h = F.gelu((1.0 + gamma) * self.pi(z_img) + beta)
            return self.out(self.drop(self.norm(h)))
        tok = torch.stack([self.pi(z_img), self.pt(z_iot)], dim=1)
        att, _ = self.attn(tok, tok, tok)
        return self.out(self.drop(self.norm(tok + att).mean(dim=1)))


# ----------------------------------------------------------------------
# Proposed Architecture: Fault-Tolerant Reliability-Routed Multimodal Net
# ----------------------------------------------------------------------
class FTRMRouter(nn.Module):
    """Fault-Tolerant Reliability-Routed Multimodal Router (`FTRM-Net`).

    Guarantees:
      1. Exact Unimodal Recovery: when m_iot=0 -> w_img=1, w_iot=0, both_present=0,
         so final logits equal calibrated camera logits identically (diff = 0.0).
         Symmetrically, when m_img=0 -> final logits equal calibrated temporal-IoT logits.
      2. Reliability-Modulated Feature + Logit Routing: combines scalar stream trust (w_img, w_iot)
         with dimension-wise gated feature denoising so partial joint corruptions retain surviving
         subspace cues (e.g. leaf color under blur + humidity baseline under drift).
      3. Calibrated Selective Abstention + Hardware Alarm: ranks sample-level risk cleanly via
         calibrated predictive confidence while flagging severe dual-stream hardware anomalies.
    """

    def __init__(self, feat_dim: int, num_classes: int, health_dim: int = 5):
        super().__init__()
        self.num_classes = num_classes
        rel_in = health_dim + 4
        self.img_rel_net = nn.Sequential(
            nn.Linear(rel_in, 32),
            nn.LayerNorm(32),
            nn.GELU(),
            nn.Linear(32, 1),
        )
        self.iot_rel_net = nn.Sequential(
            nn.Linear(rel_in, 32),
            nn.LayerNorm(32),
            nn.GELU(),
            nn.Linear(32, 1),
        )
        # Reliability-modulated feature denoising head (gated strictly by both_present)
        self.hi = nn.Linear(feat_dim, feat_dim)
        self.ht = nn.Linear(feat_dim, feat_dim)
        self.fine_gate = nn.Linear(feat_dim * 2 + 2, feat_dim)
        self.fuse_mlp = nn.Sequential(
            nn.LayerNorm(feat_dim),
            nn.Dropout(0.15),
            nn.Linear(feat_dim, feat_dim),
            nn.GELU(),
            nn.LayerNorm(feat_dim),
            nn.Linear(feat_dim, num_classes),
        )
        # Learnable blend between unimodal-routed anchor logits and denoised feature-fusion logits
        self.mix_logit = nn.Parameter(torch.tensor(0.4))

        self.register_buffer("q_img_mean", torch.zeros(1, health_dim))
        self.register_buffer("q_img_std", torch.ones(1, health_dim))
        self.register_buffer("q_iot_mean", torch.zeros(1, health_dim))
        self.register_buffer("q_iot_std", torch.ones(1, health_dim))
        self.register_buffer("temp_img", torch.ones(1))
        self.register_buffer("temp_iot", torch.ones(1))
        self.register_buffer("temp_final", torch.ones(1))

    @staticmethod
    def _dist_stats(logits: torch.Tensor, temp: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        probs = torch.softmax(logits / temp.clamp_min(0.05), dim=1)
        log_c = math.log(max(logits.shape[1], 2))
        ent = -(probs * probs.clamp_min(1e-8).log()).sum(dim=1, keepdim=True) / log_c
        top2 = torch.topk(probs, k=min(2, probs.shape[1]), dim=1).values
        max_conf = top2[:, 0:1]
        margin = top2[:, 0:1] - (top2[:, 1:2] if top2.shape[1] > 1 else 0.0)
        return probs, ent, max_conf, margin

    def forward(
        self,
        z_img: torch.Tensor,
        logits_img: torch.Tensor,
        q_img_raw: torch.Tensor,
        z_iot: torch.Tensor,
        logits_iot: torch.Tensor,
        q_iot_raw: torch.Tensor,
        present_mask: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        B = z_img.shape[0]
        if present_mask is None:
            present_mask = z_img.new_ones((B, 2))

        cal_img = logits_img / self.temp_img.clamp_min(0.05)
        cal_iot = logits_iot / self.temp_iot.clamp_min(0.05)

        p_img, ent_img, conf_img, marg_img = self._dist_stats(logits_img, self.temp_img)
        p_iot, ent_iot, conf_iot, marg_iot = self._dist_stats(logits_iot, self.temp_iot)

        m_prob = 0.5 * (p_img + p_iot)
        kl_i = (p_img * (p_img.clamp_min(1e-8).log() - m_prob.clamp_min(1e-8).log())).sum(dim=1, keepdim=True)
        kl_t = (p_iot * (p_iot.clamp_min(1e-8).log() - m_prob.clamp_min(1e-8).log())).sum(dim=1, keepdim=True)
        both_present = present_mask[:, 0:1] * present_mask[:, 1:2]
        js_div = (0.5 * (kl_i + kl_t) / math.log(2.0)).clamp(0.0, 1.0) * both_present

        qi = ((q_img_raw - self.q_img_mean) / self.q_img_std.clamp_min(1e-4)).clamp(-8.0, 8.0)
        qt = ((q_iot_raw - self.q_iot_mean) / self.q_iot_std.clamp_min(1e-4)).clamp(-8.0, 8.0)

        r_img = self.img_rel_net(torch.cat([qi, ent_img, conf_img, marg_img, js_div], dim=1))
        r_iot = self.iot_rel_net(torch.cat([qt, ent_iot, conf_iot, marg_iot, js_div], dim=1))
        raw_rel = torch.cat([r_img, r_iot], dim=1)

        # Hard presence mask -> Exact Unimodal Recovery when either stream is unplugged
        masked_rel = torch.where(present_mask > 0.5, raw_rel, raw_rel.new_full(raw_rel.shape, -1e9))
        weights = torch.softmax(masked_rel, dim=1)
        w_img = weights[:, 0:1]
        w_iot = weights[:, 1:2]

        anchor_logits = w_img * cal_img + w_iot * cal_iot

        # Reliability-conditioned feature fusion (strictly zeroed when a stream is unplugged!)
        fi = torch.tanh(self.hi(z_img))
        ft = torch.tanh(self.ht(z_iot))
        fg = torch.sigmoid(self.fine_gate(torch.cat([z_img, z_iot, w_img, w_iot], dim=1)))
        # Combine coarse scalar reliability trust with fine per-channel survival gate
        eff_g = 0.5 * w_img + 0.5 * fg
        fused_feat = eff_g * fi + (1.0 - eff_g) * ft
        feat_logits = self.fuse_mlp(fused_feat)

        alpha_mix = torch.sigmoid(self.mix_logit) * both_present
        final_logits = (1.0 - alpha_mix) * anchor_logits + alpha_mix * feat_logits

        p_final = torch.softmax(final_logits / self.temp_final.clamp_min(0.05), dim=1)
        max_p = p_final.max(dim=1).values
        ent_final = -(p_final * p_final.clamp_min(1e-8).log()).sum(dim=1) / math.log(max(self.num_classes, 2))
        # Within-condition & cross-condition calibrated selective risk score
        uncertainty = 0.70 * (1.0 - max_p) + 0.30 * ent_final

        # Explicit hardware anomaly score for farm maintenance alerts
        img_anom = (qi.abs().mean(dim=1) / 3.0).clamp(0.0, 2.0)
        iot_anom = (qt.abs().mean(dim=1) / 3.0).clamp(0.0, 2.0)
        hw_alarm = torch.minimum(img_anom, iot_anom) * both_present.squeeze(1)

        return {
            "logits": final_logits,
            "weights": weights,
            "uncertainty": uncertainty,
            "hw_alarm": hw_alarm,
        }


class CleanOnlyOODRouter:
    """Training-free / Clean-Only Test-Time Reliability Router (`TTR-OOD`).

    Fits strictly on clean training distribution moments and clean validation
    95th-percentile OOD thresholds (zero exposure to synthetic corruptions).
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
        self.temp_img = temp_img
        self.temp_iot = temp_iot
        self.temp_film = temp_film

        feat_i_tr = self._desc(q_img_tr, z_img_tr)
        feat_t_tr = self._desc(q_iot_tr, z_iot_tr)
        self.mu_i = feat_i_tr.mean(dim=0, keepdim=True)
        self.sd_i = feat_i_tr.std(dim=0, keepdim=True).clamp_min(1e-3)
        self.mu_t = feat_t_tr.mean(dim=0, keepdim=True)
        self.sd_t = feat_t_tr.std(dim=0, keepdim=True).clamp_min(1e-3)

        di_va = self._ood_score(q_img_va, z_img_va, lg_img_va, self.mu_i, self.sd_i, temp_img)
        dt_va = self._ood_score(q_iot_va, z_iot_va, lg_iot_va, self.mu_t, self.sd_t, temp_iot)
        self.tau_i = float(torch.quantile(di_va, 0.95).item())
        self.tau_t = float(torch.quantile(dt_va, 0.95).item())

    @staticmethod
    def _desc(q: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        return torch.cat([q, z.norm(dim=1, keepdim=True)], dim=1)

    @classmethod
    def _ood_score(
        cls, q: torch.Tensor, z: torch.Tensor, lg: torch.Tensor,
        mu: torch.Tensor, sd: torch.Tensor, temp: float,
    ) -> torch.Tensor:
        d = cls._desc(q, z)
        z_dist = ((d - mu) / sd).abs().mean(dim=1)
        probs = torch.softmax(lg / max(temp, 0.05), dim=1)
        ent = -(probs * probs.clamp_min(1e-8).log()).sum(dim=1) / math.log(max(lg.shape[1], 2))
        return z_dist + 1.5 * ent

    def predict(
        self, pack: dict[str, torch.Tensor], film_logits_cpu: torch.Tensor
    ) -> tuple:
        qi, zi, lgi = pack["q_img"], pack["z_img"], pack["lg_img"]
        qt, zt, lgt = pack["q_iot"], pack["z_iot"], pack["lg_iot"]
        pm = pack["pmask"]

        di = self._ood_score(qi, zi, lgi, self.mu_i, self.sd_i, self.temp_img)
        dt = self._ood_score(qt, zt, lgt, self.mu_t, self.sd_t, self.temp_iot)
        ex_i = F.relu(di - self.tau_i)
        ex_t = F.relu(dt - self.tau_t)

        rel_i = torch.exp(-0.85 * ex_i) * pm[:, 0]
        rel_t = torch.exp(-0.85 * ex_t) * pm[:, 1]
        co_clean = (rel_i * rel_t).unsqueeze(1)

        denom = (rel_i + rel_t).clamp_min(1e-8)
        w_img = (rel_i / denom).unsqueeze(1)
        w_iot = (rel_t / denom).unsqueeze(1)
        both_zero = (pm[:, 0] < 0.5) & (pm[:, 1] < 0.5)
        w_img[both_zero] = 0.5
        w_iot[both_zero] = 0.5

        p_film = torch.softmax(film_logits_cpu / max(self.temp_film, 0.05), dim=1)
        p_img = torch.softmax(lgi / max(self.temp_img, 0.05), dim=1)
        p_iot = torch.softmax(lgt / max(self.temp_iot, 0.05), dim=1)

        p_out = co_clean * p_film + (1.0 - co_clean) * (w_img * p_img + w_iot * p_iot)
        logits_out = p_out.clamp_min(1e-8).log()
        unc = (1.0 - p_out.max(dim=1).values) + 0.15 * torch.tanh(torch.minimum(ex_i, ex_t))
        return logits_out.numpy(), unc.numpy(), torch.cat([w_img, w_iot], dim=1).numpy()
