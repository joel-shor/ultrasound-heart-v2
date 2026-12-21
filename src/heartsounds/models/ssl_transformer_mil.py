"""P4: Pure-SSL Audio Spectrogram Transformer MIL Family (`EAT-Base`, `Dasheng-Base`, `M2D`).

Wraps three state-of-the-art non-supervised audio spectrogram Vision Transformers (~86-90M params)
with exact checkpoint loading, sliding-window 2D spatial token preservation (preventing positional
extrapolation on 30-180s clips), Stage-A & Stage-B Masked Spectrogram Continued Pretraining (CP),
4-band frequency readout (when F_patches > 1), decoupled `TempogramLagStem2D`, 2-layer BiGRU,
and `MaskedGatedAttentionMILPool`.

Variants selected via `cfg.backbone`:
- `"eat_base"`     -> `worstchan/EAT-base_epoch30_pretrain` (16x16 patches, post-LN + pre_norm)
- `"dasheng_base"` -> `mispeech/dasheng-base` (`64x4` mel-band x time patches, pre-LN, 272k h MAE)
- `"m2d_vit_base"` -> `nttcslab/m2d` pure SSL `mr7` (`16x16` patches, pre-LN)
"""

from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

from heartsounds.config import ModelConfig
from heartsounds.models.pooling import MaskedGatedAttentionMILPool, make_length_mask
from heartsounds.models.spec_tempogram_mil import OnGPUDopplerDualFrontend, TempogramLagStem2D
from heartsounds.schema import SUBTYPE_TO_INDEX


class _ViTBlock(nn.Module):
    """12-head 768-d ViT block supporting both Pre-LN (`M2D`, `Dasheng`) and Post-LN (`EAT`)."""

    def __init__(
        self,
        dim: int = 768,
        num_heads: int = 12,
        mlp_ratio: float = 4.0,
        dropout: float = 0.1,
        post_ln: bool = False,
    ) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.post_ln = post_ln

        self.norm1 = nn.LayerNorm(dim, eps=1e-6)
        self.qkv = nn.Linear(dim, dim * 3, bias=True)
        self.proj = nn.Linear(dim, dim, bias=True)
        self.attn_drop = dropout

        self.norm2 = nn.LayerNorm(dim, eps=1e-6)
        hidden = int(dim * mlp_ratio)
        self.fc1 = nn.Linear(dim, hidden, bias=True)
        self.act = nn.GELU()
        self.drop = nn.Dropout(dropout)
        self.fc2 = nn.Linear(hidden, dim, bias=True)

    def _self_attn(self, x: torch.Tensor) -> torch.Tensor:
        bsz, seq_len, dim = x.shape
        qkv = (
            self.qkv(x)
            .reshape(bsz, seq_len, 3, self.num_heads, self.head_dim)
            .permute(2, 0, 3, 1, 4)
        )
        q, k, v = qkv.unbind(0)
        attn_out = F.scaled_dot_product_attention(
            q,
            k,
            v,
            dropout_p=self.attn_drop if self.training else 0.0,
        )
        return self.proj(attn_out.transpose(1, 2).reshape(bsz, seq_len, dim))

    def _mlp(self, x: torch.Tensor) -> torch.Tensor:
        return self.drop(self.fc2(self.drop(self.act(self.fc1(x)))))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.post_ln:
            x = self.norm1(x + self._self_attn(x))
            x = self.norm2(x + self._mlp(x))
            return x
        x = x + self._self_attn(self.norm1(x))
        x = x + self._mlp(self.norm2(x))
        return x


class PureSSLViTSpecEncoder(nn.Module):
    """Unified 2D Spectrogram ViT Encoder supporting `EAT-Base`, `Dasheng-Base`, and `M2D-Base`."""

    CHUNK_FRAMES = 512  # 10.24s @ 50 Hz -> exact multiple of 16 and 4

    def __init__(
        self,
        variant: str,
        *,
        n_mels: int = 96,
        in_chans: int = 3,
        embed_dim: int = 768,
        depth: int = 12,
        num_heads: int = 12,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.variant = variant.strip().lower()
        if self.variant not in ("eat_base", "dasheng_base", "m2d_vit_base"):
            raise ValueError(
                f"Unknown SSL ViT variant={variant!r}; expected eat_base | dasheng_base | m2d_vit_base"
            )
        self.n_mels = int(n_mels)
        self.in_chans = int(in_chans)
        self.embed_dim = int(embed_dim)
        self.depth = int(depth)

        if self.variant == "dasheng_base":
            # Dasheng uses (64, 4) patches over n_mels=64
            self.patch_f, self.patch_t = 64, 4
            self.post_ln = False
        elif self.variant == "eat_base":
            self.patch_f, self.patch_t = 16, 16
            self.post_ln = True
        else:
            self.patch_f, self.patch_t = 16, 16
            self.post_ln = False

        self.grid_f = max(1, self.n_mels // self.patch_f)
        self.max_grid_t = self.CHUNK_FRAMES // self.patch_t

        self.patch_proj = nn.Conv2d(
            in_chans,
            embed_dim,
            kernel_size=(self.patch_f, self.patch_t),
            stride=(self.patch_f, self.patch_t),
            bias=True,
        )
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.pos_embed = nn.Parameter(
            torch.zeros(1, self.grid_f * self.max_grid_t, embed_dim)
        )
        self.pre_norm = nn.LayerNorm(embed_dim, eps=1e-6) if self.post_ln else nn.Identity()
        self.blocks = nn.ModuleList(
            [
                _ViTBlock(
                    dim=embed_dim,
                    num_heads=num_heads,
                    mlp_ratio=4.0,
                    dropout=dropout,
                    post_ln=self.post_ln,
                )
                for _ in range(depth)
            ]
        )
        self.final_norm = nn.Identity() if self.post_ln else nn.LayerNorm(embed_dim, eps=1e-6)

    def _encode_single_chunk(self, chunk: torch.Tensor) -> torch.Tensor:
        """Encode `(B, 3, F, T_chunk <= 512)` -> `(B, D, grid_f, grid_t)`."""
        patches = self.patch_proj(chunk)  # (B, D, Fp, Tp)
        bsz, dim, fp, tp = patches.shape
        tokens = patches.flatten(2).transpose(1, 2)  # (B, Fp*Tp, D)

        pos_2d = self.pos_embed.reshape(1, self.grid_f, self.max_grid_t, dim)
        if fp != self.grid_f or tp > self.max_grid_t:
            pos_2d = F.interpolate(
                pos_2d.permute(0, 3, 1, 2), size=(fp, tp), mode="bilinear", align_corners=False
            ).permute(0, 2, 3, 1)
        else:
            pos_2d = pos_2d[:, :fp, :tp, :]

        tokens = tokens + pos_2d.reshape(1, fp * tp, dim)
        cls = self.cls_token.expand(bsz, -1, -1)
        x = torch.cat([cls, tokens], dim=1)
        x = self.pre_norm(x)
        for blk in self.blocks:
            x = blk(x)
        x = self.final_norm(x)
        spatial = x[:, 1:, :].transpose(1, 2).reshape(bsz, dim, fp, tp)
        return spatial

    def forward(self, spec: torch.Tensor) -> torch.Tensor:
        """Encode arbitrary-width `(B, 3, F, T)` in non-overlapping 512-frame chunks -> `(B, D, Fp, T_p)`."""
        t_total = spec.shape[-1]
        rem = t_total % self.patch_t
        if rem != 0:
            spec = F.pad(spec, (0, self.patch_t - rem))
            t_total = spec.shape[-1]

        if t_total <= self.CHUNK_FRAMES:
            return self._encode_single_chunk(spec)

        outs: list[torch.Tensor] = []
        for st in range(0, t_total, self.CHUNK_FRAMES):
            sub = spec[..., st : st + self.CHUNK_FRAMES]
            if sub.shape[-1] < self.patch_t:
                sub = F.pad(sub, (0, self.patch_t - sub.shape[-1]))
            outs.append(self._encode_single_chunk(sub))
        return torch.cat(outs, dim=-1)


def _read_checkpoint_dict(ckpt_path: Path) -> dict[str, torch.Tensor]:
    if ckpt_path.is_dir():
        st_files = sorted(ckpt_path.glob("*.safetensors"))
        if st_files:
            return load_file(str(st_files[0]), device="cpu")
        pt_files = (
            sorted(ckpt_path.glob("*.bin"))
            + sorted(ckpt_path.glob("*.pt"))
            + sorted(ckpt_path.glob("*.pth"))
        )
        if not pt_files:
            raise FileNotFoundError(f"No checkpoint weights found inside {ckpt_path}")
        ckpt_path = pt_files[0]

    if ckpt_path.suffix == ".safetensors":
        return load_file(str(ckpt_path), device="cpu")
    raw = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    if isinstance(raw, dict) and "state_dict" in raw and isinstance(raw["state_dict"], dict):
        raw = raw["state_dict"]
    if isinstance(raw, dict) and "model" in raw and isinstance(raw["model"], dict):
        raw = raw["model"]
    return raw


def load_pure_ssl_vit_weights(encoder: PureSSLViTSpecEncoder, ckpt_path: str | Path) -> int:
    """Strictly load all 12 ViT blocks + patch stem + 2D-interpolated pos_embed."""
    src = _read_checkpoint_dict(Path(ckpt_path))
    variant = encoder.variant

    if variant == "m2d_vit_base":
        prefix = "module.ar.runtime.backbone."
        patch_w = src[f"{prefix}patch_embed.proj.weight"]  # (768, 1, 16, 16)
        patch_b = src[f"{prefix}patch_embed.proj.bias"]
        cls_tok = src[f"{prefix}cls_token"]
        raw_pos = src[f"{prefix}pos_embed"][:, 1:, :]  # (1, 310=5*62, 768)
        pos_2d = raw_pos.reshape(1, 5, 62, encoder.embed_dim).permute(0, 3, 1, 2)
    elif variant == "eat_base":
        prefix = "model."
        # EAT stores (T, F) patches; transpose (16, 16) spatial axes cleanly to (F, T)
        patch_w = src[f"{prefix}local_encoder.proj.weight"].transpose(2, 3).contiguous()
        patch_b = src[f"{prefix}local_encoder.proj.bias"]
        cls_tok = src[f"{prefix}extra_tokens"]
        raw_pos = src[f"{prefix}fixed_positional_encoder.positions"][:, :512, :]  # (1, 64*8, 768)
        # EAT 1024x128 -> 64 time x 8 freq -> transpose to (1, D, 8 freq, 64 time)
        pos_2d = raw_pos.reshape(1, 64, 8, encoder.embed_dim).permute(0, 3, 2, 1)
    else:
        prefix = "encoder."
        patch_w = src[f"{prefix}patch_embed.proj.weight"]  # (768, 1, 64, 4)
        patch_b = src[f"{prefix}patch_embed.proj.bias"]
        cls_tok = torch.zeros_like(encoder.cls_token)
        # Dasheng time_pos_embed is (1, 768, 1, 252)
        pos_2d = src[f"{prefix}time_pos_embed"]

    # Repeat 1-channel spectrogram patch kernel across 3 Doppler channels scaled by 1/3
    if patch_w.shape[1] == 1 and encoder.in_chans != 1:
        patch_w = patch_w.repeat(1, encoder.in_chans, 1, 1) / float(encoder.in_chans)

    pos_interp = (
        F.interpolate(
            pos_2d.float(),
            size=(encoder.grid_f, encoder.max_grid_t),
            mode="bilinear",
            align_corners=False,
        )
        .permute(0, 2, 3, 1)
        .reshape(1, encoder.grid_f * encoder.max_grid_t, encoder.embed_dim)
    )

    mapped: dict[str, torch.Tensor] = {
        "patch_proj.weight": patch_w,
        "patch_proj.bias": patch_b,
        "cls_token": cls_tok,
        "pos_embed": pos_interp,
    }
    if variant == "eat_base":
        mapped["pre_norm.weight"] = src["model.pre_norm.weight"]
        mapped["pre_norm.bias"] = src["model.pre_norm.bias"]
    else:
        norm_pfx = f"{prefix}norm."
        if f"{norm_pfx}weight" in src:
            mapped["final_norm.weight"] = src[f"{norm_pfx}weight"]
            mapped["final_norm.bias"] = src[f"{norm_pfx}bias"]

    for i in range(encoder.depth):
        bp = f"{prefix}blocks.{i}."
        mapped[f"blocks.{i}.norm1.weight"] = src[f"{bp}norm1.weight"]
        mapped[f"blocks.{i}.norm1.bias"] = src[f"{bp}norm1.bias"]
        mapped[f"blocks.{i}.qkv.weight"] = src[f"{bp}attn.qkv.weight"]
        mapped[f"blocks.{i}.qkv.bias"] = src[f"{bp}attn.qkv.bias"]
        mapped[f"blocks.{i}.proj.weight"] = src[f"{bp}attn.proj.weight"]
        mapped[f"blocks.{i}.proj.bias"] = src[f"{bp}attn.proj.bias"]
        mapped[f"blocks.{i}.norm2.weight"] = src[f"{bp}norm2.weight"]
        mapped[f"blocks.{i}.norm2.bias"] = src[f"{bp}norm2.bias"]
        mapped[f"blocks.{i}.fc1.weight"] = src[f"{bp}mlp.fc1.weight"]
        mapped[f"blocks.{i}.fc1.bias"] = src[f"{bp}mlp.fc1.bias"]
        mapped[f"blocks.{i}.fc2.weight"] = src[f"{bp}mlp.fc2.weight"]
        mapped[f"blocks.{i}.fc2.bias"] = src[f"{bp}mlp.fc2.bias"]

    encoder.load_state_dict(mapped, strict=True)
    return len(mapped)


class SSLTransformerMILNet(nn.Module):
    """Pure-SSL Spectrogram ViT (`EAT-Base` / `Dasheng-Base` / `M2D`) + Tempogram + BiGRU + MIL."""

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.variant = cfg.backbone.strip().lower()
        n_mels = 64 if self.variant == "dasheng_base" else int(cfg.n_mels or 96)
        if self.variant != "dasheng_base" and n_mels % 16 != 0:
            n_mels = 96

        self.frontend = OnGPUDopplerDualFrontend(n_mels=n_mels, spec_augment=True)
        depth = 12 if cfg.pretrained else 3
        embed_dim = 768 if cfg.pretrained else 192
        num_heads = 12 if cfg.pretrained else 6

        self.encoder = PureSSLViTSpecEncoder(
            self.variant,
            n_mels=n_mels,
            in_chans=3,
            embed_dim=embed_dim,
            depth=depth,
            num_heads=num_heads,
            dropout=min(0.2, cfg.dropout * 0.5),
        )
        if cfg.pretrained and cfg.pretrained_ckpt_path:
            n_loaded = load_pure_ssl_vit_weights(self.encoder, cfg.pretrained_ckpt_path)
            print(
                f"[SSLTransformerMILNet:{self.variant}] Loaded {n_loaded} pure-SSL ViT tensors "
                f"from {cfg.pretrained_ckpt_path}",
                flush=True,
            )
        if cfg.freeze_backbone_layers > 0:
            for i in range(min(cfg.freeze_backbone_layers, len(self.encoder.blocks))):
                for p in self.encoder.blocks[i].parameters():
                    p.requires_grad = False

        self.patch_t = self.encoder.patch_t
        self.n_bands = min(max(1, int(cfg.freq_subbands)), self.encoder.grid_f)
        spec_feat_dim = 2 * self.n_bands * embed_dim if self.n_bands > 1 else embed_dim

        proj_dim = int(cfg.channels) * 2
        tempo_dim = int(cfg.channels)
        tempo_stride = 16 if self.patch_t >= 16 else 8
        self.tempo_stem = TempogramLagStem2D(
            temporal_stride=tempo_stride, out_dim=tempo_dim, dropout=cfg.dropout * 0.5
        )
        self.temporal_neck = nn.Sequential(
            nn.Conv1d(spec_feat_dim + tempo_dim, proj_dim, kernel_size=3, padding=1),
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
        spec, _, spec_lengths = self.frontend(waveforms, lengths)
        return spec, spec_lengths

    def encode_masked_2d(self, masked_spec: torch.Tensor) -> torch.Tensor:
        """2D spatial encoding `(B, D, Fp, Tp)` for Stage-A/B Doppler Continued Pretraining."""
        return self.encoder(masked_spec)

    @property
    def ssl_out_channels(self) -> int:
        return self.encoder.embed_dim

    @property
    def ssl_target_channels(self) -> int:
        return 3

    def forward(
        self, waveforms: torch.Tensor, lengths: torch.Tensor
    ) -> dict[str, torch.Tensor]:
        img, tempo, spec_lengths = self.frontend(waveforms, lengths)
        min_t = max(64, self.patch_t * 2)
        if img.shape[-1] < min_t:
            pad_amt = min_t - img.shape[-1]
            img = F.pad(img, (0, pad_amt))
            tempo = F.pad(tempo, (0, pad_amt))

        grid = self.encoder(img)  # (B, D, Fp, Tp)
        bsz, dim, fp, tp = grid.shape
        if self.n_bands <= 1 or fp == 1:
            s_seq = grid.squeeze(2) if fp == 1 else grid.mean(dim=2)
        else:
            avg_b = F.adaptive_avg_pool2d(grid, (self.n_bands, tp)).reshape(
                bsz, dim * self.n_bands, tp
            )
            max_b = F.adaptive_max_pool2d(grid, (self.n_bands, tp)).reshape(
                bsz, dim * self.n_bands, tp
            )
            s_seq = torch.cat([avg_b, max_b], dim=1)

        out_lengths = torch.clamp(
            (spec_lengths + self.patch_t - 1) // self.patch_t, min=1, max=tp
        )
        mask_b1t = make_length_mask(out_lengths, tp).to(s_seq.dtype).unsqueeze(1)
        t_raw = self.tempo_stem(tempo, target_t=max(tp, 4))
        t_seq = (
            t_raw
            if t_raw.shape[-1] == tp
            else F.interpolate(t_raw, size=tp, mode="linear", align_corners=False)
        )

        seq = self.temporal_neck(torch.cat([s_seq, t_seq], dim=1) * mask_b1t) * mask_b1t
        packed = pack_padded_sequence(
            seq.transpose(1, 2), out_lengths.detach().cpu(), batch_first=True, enforce_sorted=False
        )
        gru_p, _ = self.temporal_gru(packed)
        gru_out, _ = pad_packed_sequence(gru_p, batch_first=True, total_length=tp)
        seq = self.post_norm(seq.transpose(1, 2) + gru_out).transpose(1, 2) * mask_b1t

        pooled, attn = self.pool(seq, out_lengths)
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
