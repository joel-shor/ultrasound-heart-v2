"""P5: Low-Shortcut Domain & Modality-Diverse Pretrained Model Families.

1. `CardioPHONMILNet` (`model.name = "cardiophon_mil"`):
   Exact `4,000 Hz` `AudioNTT2022Encoder` (`5.3M` params, BYOL-A2 pretrained exclusively on
   `13,026` cardiac PCG recordings — zero ImageNet/AudioSet supervision) producing frame-level
   `3,072`-d cardiac representations fused with `TempogramLagStem2D`, 2-layer BiGRU, and
   `MaskedGatedAttentionMILPool`.
2. `PaPaGeiEnvelopeMILNet` (`model.name = "papagei_envelope_mil"`):
   Exact 18-block `PaPaGei-S` 1D ResNet (`5.7M` params, pretrained on `57,000 h` / `20M`
   `125 Hz` cardiac PPG pulse segments) applied strictly to `125 Hz` multi-band Doppler
   cardiac energy envelopes over sliding windows at both native fetal rate (`1.0x`) and
   fetal-to-adult pulse-matched rate (`0.5x`) — physically immune to high-frequency
   microphone/room timbre shortcuts.
3. `MERTRhythmMILNet` (`model.name = "mert_rhythm_mil"`):
   `MERT-v1-95M` (`95M` params, `160,000 h` music rhythm/CQT/RVQ SSL) with learned layer-wise
   weighting across all transformer layers (lower acoustic layers frozen, upper rhythm/meter
   layers adapted) fused with `TempogramLagStem2D`, BiGRU, and `MaskedGatedAttentionMILPool`.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchaudio.functional as AF
import torchaudio.transforms as T
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

from heartsounds.config import ModelConfig
from heartsounds.models.pooling import MaskedGatedAttentionMILPool, make_length_mask
from heartsounds.models.spec_tempogram_mil import (
    OnGPUDopplerDualFrontend,
    TempogramLagStem2D,
    _apply_spec_augment,
    _masked_instance_norm,
)
from heartsounds.schema import SUBTYPE_TO_INDEX

# =============================================================================
# 1. CardioPHON 4 kHz BYOL-A2 MIL Network
# =============================================================================


class AudioNTT2022Encoder(nn.Module):
    """Exact 1-to-1 `CardioPHON` (`AudioNTT2022Encoder`) backbone at 4,000 Hz (`n_mels=64`)."""

    def __init__(
        self,
        n_mels: int = 64,
        d: int = 3072,
        base_d: int = 64,
        mlp_hidden_d: int = 2048,
        conv_layers: int = 2,
        dropout: float = 0.3,
    ) -> None:
        super().__init__()
        self.n_mels = int(n_mels)
        self.out_dim = int(d)
        convs: list[nn.Module] = [
            nn.Conv2d(1, base_d, 3, stride=1, padding=1),
            nn.BatchNorm2d(base_d),
            nn.ReLU(),
            nn.MaxPool2d(2, stride=2),
        ]
        for _ in range(1, conv_layers):
            convs.extend(
                [
                    nn.Conv2d(base_d, base_d, 3, stride=1, padding=1),
                    nn.BatchNorm2d(base_d),
                    nn.ReLU(),
                    nn.MaxPool2d(2, stride=2),
                ]
            )
        self.features = nn.Sequential(*convs)
        self.conv_d = base_d * (n_mels // (2**conv_layers))
        self.fc = nn.Sequential(
            nn.Linear(self.conv_d, mlp_hidden_d),
            nn.ReLU(),
            nn.Dropout(p=dropout),
            nn.Linear(mlp_hidden_d, d - self.conv_d),
            nn.ReLU(),
        )

    def forward_2d(self, x: torch.Tensor) -> torch.Tensor:
        """Return spatial feature map `(B, 64, F/4, T/4)` for masked SSL reconstruction."""
        return self.features(x)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return frame embeddings `(B, T/4, 3072)` without global temporal pooling."""
        feat = self.features(x)  # (B, 64, 16, T/4)
        feat_bt = feat.permute(0, 3, 2, 1)  # (B, T', 16, 64)
        bsz, t_out, f_out, ch = feat_bt.shape
        flat = feat_bt.reshape(bsz, t_out, f_out * ch)  # (B, T', 1024)
        x_fc = self.fc(flat)  # (B, T', 2048)
        return torch.cat([flat, x_fc], dim=-1)  # (B, T', 3072)


def load_cardiophon_weights(encoder: AudioNTT2022Encoder, ckpt_path: str | Path) -> int:
    """Strictly load all 18 tensors from `pretrained_physionet_2022_4kHz.pth`."""
    raw = torch.load(Path(ckpt_path), map_location="cpu", weights_only=False)
    if isinstance(raw, dict) and "state_dict" in raw:
        raw = raw["state_dict"]
    if isinstance(raw, dict) and "model" in raw and isinstance(raw["model"], dict):
        raw = raw["model"]

    cleaned: dict[str, torch.Tensor] = {}
    for k, v in raw.items():
        if not hasattr(v, "shape"):
            continue
        nk = k[len("model.") :] if k.startswith("model.") else k
        if nk.startswith(("features.", "fc.")):
            cleaned[nk] = v
    encoder.load_state_dict(cleaned, strict=True)
    return len(cleaned)


class CardioPHONMILNet(nn.Module):
    """`CardioPHON` 4 kHz cardiac SSL encoder + decoupled Tempogram + BiGRU + Attention MIL."""

    SAMPLE_RATE = 4000
    HOP_LENGTH = 160  # Exact CardioPHON 4kHz hop (40 ms -> 25 Hz; after 4x pool -> 6.25 Hz)
    N_MELS = 64

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.mel = T.MelSpectrogram(
            sample_rate=self.SAMPLE_RATE,
            n_fft=512,
            win_length=512,
            hop_length=self.HOP_LENGTH,
            f_min=60.0,
            f_max=2000.0,
            n_mels=self.N_MELS,
            power=2.0,
            center=True,
        )
        # Dual-frontend purely for the 41-300 BPM lag-preserving tempogram stream (50 Hz -> stride 8 -> 6.25 Hz)
        self.dual_tempo = OnGPUDopplerDualFrontend(n_mels=64, spec_augment=False)
        self.backbone = AudioNTT2022Encoder(n_mels=self.N_MELS, d=3072, dropout=cfg.dropout)

        if cfg.pretrained and cfg.pretrained_ckpt_path:
            n_loaded = load_cardiophon_weights(self.backbone, cfg.pretrained_ckpt_path)
            print(
                f"[CardioPHON] Loaded {n_loaded} 4 kHz cardiac SSL tensors from {cfg.pretrained_ckpt_path}",
                flush=True,
            )

        proj_dim = int(cfg.channels) * 2
        tempo_dim = int(cfg.channels)
        self.tempo_stem = TempogramLagStem2D(
            temporal_stride=8, out_dim=tempo_dim, dropout=cfg.dropout * 0.5
        )
        self.spec_proj = nn.Sequential(
            nn.Conv1d(3072, proj_dim, kernel_size=1),
            nn.GELU(),
        )
        self.temporal_neck = nn.Sequential(
            nn.Conv1d(proj_dim + tempo_dim, proj_dim, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Dropout(cfg.dropout),
            nn.Conv1d(proj_dim, proj_dim, kernel_size=3, padding=1),
            nn.GELU(),
        )
        self.temporal_gru = nn.GRU(
            input_size=proj_dim,
            hidden_size=proj_dim // 2,
            num_layers=2,
            batch_first=True,
            bidirectional=True,
            dropout=cfg.dropout if cfg.dropout > 0 else 0.0,
        )
        self.post_norm = nn.LayerNorm(proj_dim)
        self.pool = MaskedGatedAttentionMILPool(
            in_dim=proj_dim,
            attn_dim=cfg.channels,
            topk=max(2, cfg.topk_pool // 2),
            dropout=cfg.dropout * 0.5,
        )
        pooled_dim = proj_dim * self.pool.out_dim_multiplier
        self.head_norm = nn.LayerNorm(pooled_dim)
        self.head_drop = nn.Dropout(cfg.dropout)
        self.binary_head = nn.Linear(pooled_dim, 1)
        self.subtype_head = nn.Linear(pooled_dim, len(SUBTYPE_TO_INDEX))
        self.quality_head = nn.Linear(pooled_dim, 1) if cfg.aux_quality_head else None
        self.ectopy_head = nn.Linear(pooled_dim, 1) if cfg.aux_ectopy_head else None

    def extract_clean_spectrogram(
        self, waveforms: torch.Tensor, lengths: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Extract 1-channel `(B, 1, 64, T_25hz)` log-mel spectrogram for CardioPHON & SSL CP."""
        with torch.amp.autocast(device_type=waveforms.device.type, enabled=False):
            wav32 = waveforms.float()
            smask = make_length_mask(lengths, wav32.shape[1]).to(wav32.dtype)
            m = torch.log(self.mel(wav32 * smask).clamp(min=1e-7)).unsqueeze(1)  # (B, 1, 64, T)
            t_frames = m.shape[-1]
            flens = torch.clamp(lengths // self.HOP_LENGTH + 1, min=1, max=t_frames)
            fmask = make_length_mask(flens, t_frames)
            normed = _masked_instance_norm(m, fmask)
        return normed, flens

    def encode_masked_2d(self, masked_spec: torch.Tensor) -> torch.Tensor:
        """2D spatial encoding `(B, 64, 16, T/4)` used by Stage-A/B masked SSL pretraining."""
        return self.backbone.forward_2d(masked_spec)

    @property
    def ssl_out_channels(self) -> int:
        return 64

    @property
    def ssl_target_channels(self) -> int:
        return 1

    def forward(
        self, waveforms: torch.Tensor, lengths: torch.Tensor
    ) -> dict[str, torch.Tensor]:
        spec, flens = self.extract_clean_spectrogram(waveforms, lengths)
        if self.training:
            spec = _apply_spec_augment(spec, flens, freq_channels=1)
        if spec.shape[-1] < 16:
            spec = F.pad(spec, (0, 16 - spec.shape[-1]))

        _, tempo, _ = self.dual_tempo(waveforms, lengths)
        if tempo.shape[-1] < 64:
            tempo = F.pad(tempo, (0, 64 - tempo.shape[-1]))

        frame_emb = self.backbone(spec).transpose(1, 2)  # (B, 3072, T_out)
        s_feat = self.spec_proj(frame_emb)
        t_out = s_feat.shape[-1]
        out_lens = torch.clamp(flens // 4, min=1, max=t_out)
        mask_b1t = make_length_mask(out_lens, t_out).to(s_feat.dtype).unsqueeze(1)

        t_feat = self.tempo_stem(tempo, target_t=t_out)
        seq = self.temporal_neck(torch.cat([s_feat, t_feat], dim=1) * mask_b1t) * mask_b1t

        packed = pack_padded_sequence(
            seq.transpose(1, 2), out_lens.detach().cpu(), batch_first=True, enforce_sorted=False
        )
        gru_p, _ = self.temporal_gru(packed)
        gru_out, _ = pad_packed_sequence(gru_p, batch_first=True, total_length=t_out)
        seq = self.post_norm(seq.transpose(1, 2) + gru_out).transpose(1, 2) * mask_b1t

        pooled, attn = self.pool(seq, out_lens)
        h = self.head_drop(self.head_norm(pooled))
        out: dict[str, torch.Tensor] = {
            "logits": self.binary_head(h).squeeze(-1),
            "subtype_logits": self.subtype_head(h),
            "attn_weights": attn,
        }
        if self.quality_head is not None:
            out["quality_logits"] = self.quality_head(h).squeeze(-1)
        if self.ectopy_head is not None:
            out["ectopy_logits"] = self.ectopy_head(h).squeeze(-1)
        return out


# =============================================================================
# 2. PaPaGei-S 125 Hz Cardiac Pulse Envelope MIL Network (Zero Timbre Shortcut!)
# =============================================================================


class _MyConv1dPadSame(nn.Module):
    def __init__(
        self, in_channels: int, out_channels: int, kernel_size: int, stride: int, groups: int = 1
    ) -> None:
        super().__init__()
        self.kernel_size = kernel_size
        self.stride = stride
        self.conv = nn.Conv1d(in_channels, out_channels, kernel_size, stride=stride, groups=groups)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        in_dim = x.shape[-1]
        out_dim = (in_dim + self.stride - 1) // self.stride
        p = max(0, (out_dim - 1) * self.stride + self.kernel_size - in_dim)
        return self.conv(F.pad(x, (p // 2, p - p // 2)))


class _MyMaxPool1dPadSame(nn.Module):
    def __init__(self, kernel_size: int) -> None:
        super().__init__()
        self.kernel_size = kernel_size
        self.stride = kernel_size
        self.max_pool = nn.MaxPool1d(kernel_size=kernel_size, stride=kernel_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        in_dim = x.shape[-1]
        out_dim = (in_dim + self.stride - 1) // self.stride
        p = max(0, (out_dim - 1) * self.stride + self.kernel_size - in_dim)
        return self.max_pool(F.pad(x, (p // 2, p - p // 2)))


class _PaPaGeiBasicBlock(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        stride: int,
        groups: int,
        downsample: bool,
        is_first_block: bool = False,
    ) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.downsample = downsample
        self.is_first_block = is_first_block
        eff_stride = stride if downsample else 1

        self.bn1 = nn.BatchNorm1d(in_channels)
        self.relu1 = nn.ReLU()
        self.do1 = nn.Dropout(p=0.2)
        self.conv1 = _MyConv1dPadSame(in_channels, out_channels, kernel_size, eff_stride, groups)
        self.bn2 = nn.BatchNorm1d(out_channels)
        self.relu2 = nn.ReLU()
        self.do2 = nn.Dropout(p=0.2)
        self.conv2 = _MyConv1dPadSame(out_channels, out_channels, kernel_size, 1, groups)
        self.max_pool = _MyMaxPool1dPadSame(kernel_size=eff_stride)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = x
        out = x
        if not self.is_first_block:
            out = self.do1(self.relu1(self.bn1(out)))
        out = self.conv1(out)
        out = self.conv2(self.do2(self.relu2(self.bn2(out))))
        if self.downsample:
            identity = self.max_pool(identity)
        if self.out_channels != self.in_channels:
            ch1 = (self.out_channels - self.in_channels) // 2
            ch2 = self.out_channels - self.in_channels - ch1
            identity = F.pad(identity.transpose(-1, -2), (ch1, ch2)).transpose(-1, -2)
        return out + identity


class PaPaGeiBackbone1D(nn.Module):
    """Exact 18-block `PaPaGei-S` (`ResNet1DMoE` encoder trunk) producing `512`-d pulse embeddings."""

    def __init__(self) -> None:
        super().__init__()
        base_filters = 32
        n_block = 18
        self.first_block_conv = _MyConv1dPadSame(1, base_filters, kernel_size=3, stride=1)
        self.first_block_bn = nn.BatchNorm1d(base_filters)
        self.first_block_relu = nn.ReLU()

        self.basicblock_list = nn.ModuleList()
        out_ch = base_filters
        for i in range(n_block):
            is_first = i == 0
            down = (i % 2) == 1
            in_ch = base_filters if is_first else int(base_filters * (2 ** ((i - 1) // 4)))
            out_ch = in_ch * 2 if (i % 4 == 0 and i != 0) else in_ch
            self.basicblock_list.append(
                _PaPaGeiBasicBlock(
                    in_ch, out_ch, kernel_size=3, stride=2, groups=1, downsample=down, is_first_block=is_first
                )
            )
        self.final_bn = nn.BatchNorm1d(out_ch)
        self.final_relu = nn.ReLU()
        self.dense = nn.Linear(out_ch, 512)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.first_block_relu(self.first_block_bn(self.first_block_conv(x)))
        for blk in self.basicblock_list:
            out = blk(out)
        out = self.final_relu(self.final_bn(out))
        return self.dense(out.mean(dim=-1))


def load_papagei_weights(backbone: PaPaGeiBackbone1D, ckpt_path: str | Path) -> int:
    """Strictly load all trunk + dense weights from `papagei_s.pt`."""
    raw = torch.load(Path(ckpt_path), map_location="cpu", weights_only=False)
    if isinstance(raw, dict) and "state_dict" in raw:
        raw = raw["state_dict"]
    target_keys = set(backbone.state_dict().keys())
    mapped: dict[str, torch.Tensor] = {}
    for k, v in raw.items():
        nk = k[len("module.") :] if k.startswith("module.") else k
        if nk in target_keys:
            mapped[nk] = v
    missing = target_keys - set(mapped.keys())
    if missing:
        raise RuntimeError(f"PaPaGei checkpoint missing {len(missing)} trunk keys: {sorted(missing)[:5]}")
    backbone.load_state_dict(mapped, strict=True)
    return len(mapped)


class PaPaGeiEnvelopeMILNet(nn.Module):
    """Shortcut-proof `125 Hz` Cardiac Energy Envelope MIL powered by `PaPaGei-S` (`5.7M`)."""

    ENV_STRIDE = 32  # 4000 Hz / 32 = 125.0 Hz exact PaPaGei sample rate!
    WIN_SAMPLES = 500  # 4.0s @ 125 Hz (~9-11 fetal cardiac pulses per local window)
    HOP_SAMPLES = 64  # 0.512s step -> ~2 Hz temporal MIL sequence

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.encoder = PaPaGeiBackbone1D()
        if cfg.pretrained and cfg.pretrained_ckpt_path:
            n_loaded = load_papagei_weights(self.encoder, cfg.pretrained_ckpt_path)
            print(f"[PaPaGei-S] Loaded {n_loaded} 125 Hz cardiac pulse tensors from {cfg.pretrained_ckpt_path}", flush=True)

        # Learned combination of 3 cardiac Doppler energy bands into clean 1-ch pulsatile PPG-like wave
        self.env_mixer = nn.Sequential(
            nn.Conv1d(3, 8, kernel_size=7, padding=3),
            nn.GELU(),
            nn.Conv1d(8, 1, kernel_size=5, padding=2),
        )
        ch = int(cfg.channels)
        # Dual scale (1.0x fetal rate + 0.5x stretched to adult 60-95 BPM PPG rate) -> 1024-d
        self.proj = nn.Sequential(
            nn.Conv1d(1024, ch, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Dropout(cfg.dropout),
        )
        self.gru = nn.GRU(
            input_size=ch,
            hidden_size=ch // 2,
            num_layers=2,
            batch_first=True,
            bidirectional=True,
            dropout=cfg.dropout if cfg.dropout > 0 else 0.0,
        )
        self.post_norm = nn.LayerNorm(ch)
        self.pool = MaskedGatedAttentionMILPool(
            in_dim=ch,
            attn_dim=ch,
            topk=max(2, cfg.topk_pool // 2),
            dropout=cfg.dropout * 0.5,
        )
        pooled_dim = ch * self.pool.out_dim_multiplier
        self.head_norm = nn.LayerNorm(pooled_dim)
        self.head_drop = nn.Dropout(cfg.dropout)
        self.binary_head = nn.Linear(pooled_dim, 1)
        self.subtype_head = nn.Linear(pooled_dim, len(SUBTYPE_TO_INDEX))
        self.quality_head = nn.Linear(pooled_dim, 1) if cfg.aux_quality_head else None
        self.ectopy_head = nn.Linear(pooled_dim, 1) if cfg.aux_ectopy_head else None

    def _extract_125hz_envelopes(
        self, waveforms: torch.Tensor, lengths: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        with torch.amp.autocast(device_type=waveforms.device.type, enabled=False):
            w32 = waveforms.float()
            smask = make_length_mask(lengths, w32.shape[1]).to(w32.dtype)
            x = (w32 * smask).unsqueeze(1)
            lp_140 = F.avg_pool1d(x, kernel_size=29, stride=1, padding=14)
            lp_550 = F.avg_pool1d(x, kernel_size=7, stride=1, padding=3)
            b_low = lp_140.abs()
            b_mid = (lp_550 - lp_140).abs()
            b_high = (x - lp_550).abs()
            stacked = torch.cat([b_low, b_mid, b_high], dim=1)
            env_125 = torch.log1p(
                F.avg_pool1d(stacked, kernel_size=64, stride=self.ENV_STRIDE, padding=16).clamp(min=0.0)
            )
            env_lens = torch.clamp(
                (lengths + self.ENV_STRIDE - 1) // self.ENV_STRIDE, min=1, max=env_125.shape[-1]
            )
            emask = make_length_mask(env_lens, env_125.shape[-1]).to(env_125.dtype).unsqueeze(1)
            # Zero-mean unit-std per valid envelope channel
            cnt = emask.sum(dim=-1, keepdim=True).clamp(min=1.0)
            mu = (env_125 * emask).sum(dim=-1, keepdim=True) / cnt
            var = (((env_125 - mu) * emask).pow(2)).sum(dim=-1, keepdim=True) / cnt
            norm_env = ((env_125 - mu) / torch.sqrt(var + 1e-5)) * emask
        return norm_env, env_lens

    def forward(
        self, waveforms: torch.Tensor, lengths: torch.Tensor
    ) -> dict[str, torch.Tensor]:
        env3, env_lens = self._extract_125hz_envelopes(waveforms, lengths)
        emask = make_length_mask(env_lens, env3.shape[-1]).to(env3.dtype).unsqueeze(1)
        pulse_1d = self.env_mixer(env3) * emask  # (B, 1, T_125hz)

        t_env = pulse_1d.shape[-1]
        if t_env < self.WIN_SAMPLES:
            pulse_1d = F.pad(pulse_1d, (0, self.WIN_SAMPLES - t_env))
            t_env = self.WIN_SAMPLES

        # Unfold into sliding 4.0s windows (B, 1, N_win, 500)
        wins = pulse_1d.unfold(dimension=-1, size=self.WIN_SAMPLES, step=self.HOP_SAMPLES)
        bsz, _, n_win, w_len = wins.shape
        flat_native = wins.permute(0, 2, 1, 3).reshape(bsz * n_win, 1, w_len)
        # 2.0x time-expanded stream shifts fetal 140 BPM -> adult 70 BPM (PaPaGei's native HR prior!)
        flat_adult_hr = F.interpolate(
            flat_native, scale_factor=2.0, mode="linear", align_corners=False
        )

        emb_native = self.encoder(flat_native).reshape(bsz, n_win, 512)
        emb_adult = self.encoder(flat_adult_hr).reshape(bsz, n_win, 512)
        seq_in = torch.cat([emb_native, emb_adult], dim=-1).transpose(1, 2)  # (B, 1024, N_win)

        win_lens = torch.clamp(
            (env_lens - self.WIN_SAMPLES // 2) // self.HOP_SAMPLES + 1, min=1, max=n_win
        )
        wmask = make_length_mask(win_lens, n_win).to(seq_in.dtype).unsqueeze(1)
        seq = self.proj(seq_in * wmask) * wmask

        packed = pack_padded_sequence(
            seq.transpose(1, 2), win_lens.detach().cpu(), batch_first=True, enforce_sorted=False
        )
        gru_p, _ = self.gru(packed)
        gru_out, _ = pad_packed_sequence(gru_p, batch_first=True, total_length=n_win)
        seq = self.post_norm(seq.transpose(1, 2) + gru_out).transpose(1, 2) * wmask

        pooled, attn = self.pool(seq, win_lens)
        h = self.head_drop(self.head_norm(pooled))
        out: dict[str, torch.Tensor] = {
            "logits": self.binary_head(h).squeeze(-1),
            "subtype_logits": self.subtype_head(h),
            "attn_weights": attn,
        }
        if self.quality_head is not None:
            out["quality_logits"] = self.quality_head(h).squeeze(-1)
        if self.ectopy_head is not None:
            out["ectopy_logits"] = self.ectopy_head(h).squeeze(-1)
        return out


# =============================================================================
# 3. MERT-v1-95M Music Rhythm/Meter SSL MIL Network
# =============================================================================


class _TinyMockMERT(nn.Module):
    """Fast CPU-friendly mock matching MERT's `(hidden_states)` contract when `pretrained=False`."""

    def __init__(self, hidden_size: int = 768, num_layers: int = 4) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.stem = nn.Conv1d(1, hidden_size, kernel_size=16, stride=80, padding=8)
        self.layers = nn.ModuleList(
            [
                nn.TransformerEncoderLayer(
                    d_model=hidden_size, nhead=8, dim_feedforward=hidden_size * 2, batch_first=True
                )
                for _ in range(num_layers)
            ]
        )

    def forward(self, input_values: torch.Tensor, output_hidden_states: bool = True):
        x = self.stem(input_values.unsqueeze(1)).transpose(1, 2)
        states = [x]
        for lyr in self.layers:
            x = lyr(x)
            states.append(x)

        class _Out:
            hidden_states = tuple(states)
            last_hidden_state = x

        return _Out()


class MERTRhythmMILNet(nn.Module):
    """`MERT-v1-95M` rhythm/meter representation + decoupled Tempogram + BiGRU + Attention MIL."""

    WIN_SEC = 5.0
    HOP_SEC = 2.5
    SRC_SR = 4000
    MERT_SR = 24000  # Exact 6x integer upsample from 4,000 Hz!

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        if cfg.pretrained:
            from transformers import AutoModel

            repo = cfg.pretrained_ckpt_path or cfg.hf_repo_id or "m-a-p/MERT-v1-95M"
            self.encoder: nn.Module = AutoModel.from_pretrained(repo, trust_remote_code=True)
            hidden_dim = int(getattr(self.encoder.config, "hidden_size", 768))
            n_states = int(getattr(self.encoder.config, "num_hidden_layers", 12)) + 1
            self._freeze_lower_layers(cfg.freeze_backbone_layers or 8)
            print(
                f"[MERT] Loaded {repo} (hidden={hidden_dim}, froze feature_extractor + bottom "
                f"{cfg.freeze_backbone_layers or 8} transformer layers)",
                flush=True,
            )
        else:
            self.encoder = _TinyMockMERT(hidden_size=256, num_layers=3)
            hidden_dim = 256
            n_states = 4

        self.layer_weights = nn.Parameter(torch.zeros(n_states))
        self.dual_tempo = OnGPUDopplerDualFrontend(n_mels=64, spec_augment=False)

        ch = int(cfg.channels)
        self.tempo_stem = TempogramLagStem2D(
            temporal_stride=8, out_dim=ch, dropout=cfg.dropout * 0.5
        )
        self.win_proj = nn.Sequential(
            nn.Linear(hidden_dim * 2, ch * 2),
            nn.LayerNorm(ch * 2),
            nn.GELU(),
            nn.Dropout(cfg.dropout),
        )
        self.fuse_neck = nn.Sequential(
            nn.Conv1d(ch * 3, ch * 2, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Dropout(cfg.dropout),
        )
        self.gru = nn.GRU(
            input_size=ch * 2,
            hidden_size=ch,
            num_layers=2,
            batch_first=True,
            bidirectional=True,
            dropout=cfg.dropout if cfg.dropout > 0 else 0.0,
        )
        self.post_norm = nn.LayerNorm(ch * 2)
        self.pool = MaskedGatedAttentionMILPool(
            in_dim=ch * 2,
            attn_dim=ch,
            topk=max(2, cfg.topk_pool // 2),
            dropout=cfg.dropout * 0.5,
        )
        pooled_dim = (ch * 2) * self.pool.out_dim_multiplier
        self.head_norm = nn.LayerNorm(pooled_dim)
        self.head_drop = nn.Dropout(cfg.dropout)
        self.binary_head = nn.Linear(pooled_dim, 1)
        self.subtype_head = nn.Linear(pooled_dim, len(SUBTYPE_TO_INDEX))
        self.quality_head = nn.Linear(pooled_dim, 1) if cfg.aux_quality_head else None
        self.ectopy_head = nn.Linear(pooled_dim, 1) if cfg.aux_ectopy_head else None

    def _freeze_lower_layers(self, n_freeze: int) -> None:
        for name, p in self.encoder.named_parameters():
            if "feature_extractor" in name or "feature_projection" in name:
                p.requires_grad = False
            elif "encoder.layers." in name:
                parts = name.split("encoder.layers.", 1)[1].split(".")
                if parts[0].isdigit() and int(parts[0]) < n_freeze:
                    p.requires_grad = False

    def forward(
        self, waveforms: torch.Tensor, lengths: torch.Tensor
    ) -> dict[str, torch.Tensor]:
        win_4k = int(self.WIN_SEC * self.SRC_SR)
        hop_4k = int(self.HOP_SEC * self.SRC_SR)
        smask = make_length_mask(lengths, waveforms.shape[1]).to(waveforms.dtype)
        clean_wav = waveforms * smask
        if clean_wav.shape[1] < win_4k:
            clean_wav = F.pad(clean_wav, (0, win_4k - clean_wav.shape[1]))

        wins = clean_wav.unfold(dimension=1, size=win_4k, step=hop_4k)  # (B, N_win, win_4k)
        bsz, n_win, _ = wins.shape
        flat_4k = wins.reshape(bsz * n_win, win_4k)
        flat_target = (
            AF.resample(flat_4k, orig_freq=self.SRC_SR, new_freq=self.MERT_SR)
            if not isinstance(self.encoder, _TinyMockMERT)
            else flat_4k
        )

        captured_states: list[torch.Tensor] = []
        hook_handles: list[Any] = []
        if not isinstance(self.encoder, _TinyMockMERT):
            enc_sub = getattr(self.encoder, "encoder", None)
            enc_layers = getattr(enc_sub, "layers", None) if enc_sub is not None else None
            if enc_layers is not None and len(enc_layers) > 0:
                def _pre_hook(_mod: nn.Module, inp: tuple[Any, ...]) -> None:
                    if inp and isinstance(inp[0], torch.Tensor):
                        captured_states.append(inp[0])

                def _post_hook(_mod: nn.Module, _inp: tuple[Any, ...], out: Any) -> None:
                    t = out[0] if isinstance(out, tuple) else out
                    if isinstance(t, torch.Tensor):
                        captured_states.append(t)

                hook_handles.append(enc_layers[0].register_forward_pre_hook(_pre_hook))
                for lyr in enc_layers:
                    hook_handles.append(lyr.register_forward_hook(_post_hook))

        try:
            mert_out = self.encoder(flat_target, output_hidden_states=True)
        finally:
            for h_handle in hook_handles:
                h_handle.remove()

        raw_states = getattr(mert_out, "hidden_states", None)
        if raw_states is not None and len(raw_states) == self.layer_weights.shape[0]:
            h_stack = torch.stack(list(raw_states), dim=0)  # (L, B*N_win, T_m, D)
            lw = torch.softmax(self.layer_weights, dim=0).view(-1, 1, 1, 1)
            weighted = (h_stack * lw).sum(dim=0)
        elif len(captured_states) == self.layer_weights.shape[0]:
            h_stack = torch.stack(captured_states, dim=0)  # (L, B*N_win, T_m, D)
            lw = torch.softmax(self.layer_weights, dim=0).view(-1, 1, 1, 1)
            weighted = (h_stack * lw).sum(dim=0)
        else:
            weighted = mert_out.last_hidden_state  # (B*N_win, T_m, D)
        # Mean + Max pooling within each 5s window captures both baseline tempo & transient beats
        w_emb = torch.cat([weighted.mean(dim=1), weighted.amax(dim=1)], dim=-1)
        w_seq = self.win_proj(w_emb.reshape(bsz, n_win, -1)).transpose(1, 2)  # (B, 2C, N_win)

        _, tempo, _ = self.dual_tempo(waveforms, lengths)
        if tempo.shape[-1] < 64:
            tempo = F.pad(tempo, (0, 64 - tempo.shape[-1]))
        t_feat = self.tempo_stem(tempo, target_t=max(n_win, 4))
        t_aligned = F.adaptive_avg_pool1d(t_feat, n_win)

        win_lens = torch.clamp((lengths - win_4k // 2) // hop_4k + 1, min=1, max=n_win)
        wmask = make_length_mask(win_lens, n_win).to(w_seq.dtype).unsqueeze(1)
        seq = self.fuse_neck(torch.cat([w_seq, t_aligned], dim=1) * wmask) * wmask

        packed = pack_padded_sequence(
            seq.transpose(1, 2), win_lens.detach().cpu(), batch_first=True, enforce_sorted=False
        )
        gru_p, _ = self.gru(packed)
        gru_out, _ = pad_packed_sequence(gru_p, batch_first=True, total_length=n_win)
        seq = self.post_norm(seq.transpose(1, 2) + gru_out).transpose(1, 2) * wmask

        pooled, attn = self.pool(seq, win_lens)
        h = self.head_drop(self.head_norm(pooled))
        out: dict[str, torch.Tensor] = {
            "logits": self.binary_head(h).squeeze(-1),
            "subtype_logits": self.subtype_head(h),
            "attn_weights": attn,
        }
        if self.quality_head is not None:
            out["quality_logits"] = self.quality_head(h).squeeze(-1)
        if self.ectopy_head is not None:
            out["ectopy_logits"] = self.ectopy_head(h).squeeze(-1)
        return out
