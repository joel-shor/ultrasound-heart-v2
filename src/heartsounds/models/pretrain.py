"""Pretrained checkpoint loaders, Stage-A external SSL, and leak-free Stage-B per-fold Doppler SSL."""

from __future__ import annotations

import argparse
import math
import os
import shutil
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file
from torch.utils.data import DataLoader

from heartsounds.config import ExperimentConfig, load_experiment_config
from heartsounds.data.external_datasets import ExternalSSLWaveformDataset
from heartsounds.data.torch_dataset import WaveformBatch, masked_waveform_collate
from heartsounds.models.pooling import make_length_mask


def resolve_init_mode(init_mode: str, pretrained: bool) -> str:
    """Normalize `ModelConfig.init_mode` while staying backwards-compatible with `pretrained`."""
    mode = init_mode.strip().lower()
    if mode in ("", "auto"):
        return "imagenet" if pretrained else "scratch"
    valid = {
        "scratch",
        "imagenet",
        "audioset",
        "doppler_ssl",
        "audioset_doppler_ssl",
        "stage_a_ssl",
    }
    if mode not in valid:
        raise ValueError(f"Unsupported init_mode={init_mode!r}; expected one of {sorted(valid)}")
    return mode


def _map_audioset_convnext_key(src_key: str) -> str | None:
    """Translate Facebook/Pellegrini `ConvNeXt-Tiny-AT` keys to `timm` `features_only` keys."""
    if src_key.startswith("downsample_layers.0.0."):
        return "stem_0." + src_key.split("downsample_layers.0.0.", 1)[1]
    if src_key.startswith("downsample_layers.0.1."):
        return "stem_1." + src_key.split("downsample_layers.0.1.", 1)[1]

    if src_key.startswith("downsample_layers."):
        parts = src_key.split(".")
        stage_idx = parts[1]
        sub_idx = parts[2]
        param = parts[3]
        return f"stages_{stage_idx}.downsample.{sub_idx}.{param}"

    if src_key.startswith("stages."):
        parts = src_key.split(".")
        stage_idx, block_idx, layer = parts[1], parts[2], parts[3]
        if layer == "gamma":
            return f"stages_{stage_idx}.blocks.{block_idx}.gamma"
        param = parts[4]
        layer_map = {
            "dwconv": "conv_dw",
            "norm": "norm",
            "pwconv1": "mlp.fc1",
            "pwconv2": "mlp.fc2",
        }
        mapped = layer_map.get(layer)
        if mapped is None:
            return None
        return f"stages_{stage_idx}.blocks.{block_idx}.{mapped}.{param}"

    return None


def load_audioset_convnext_tiny(
    encoder: nn.Module,
    *,
    repo_id: str = "topel/ConvNeXt-Tiny-AT",
    filename: str = "model.safetensors",
) -> int:
    """Load AudioSet-2M ConvNeXt-Tiny spectrogram weights into a `timm` `features_only` encoder."""
    ckpt_path = hf_hub_download(repo_id=repo_id, filename=filename)
    src_state = load_file(ckpt_path, device="cpu")
    dst_state = encoder.state_dict()

    mapped_state: dict[str, torch.Tensor] = {}
    for src_k, tensor in src_state.items():
        dst_k = _map_audioset_convnext_key(src_k)
        if dst_k is None or dst_k not in dst_state:
            continue
        target_shape = dst_state[dst_k].shape
        if dst_k == "stem_0.weight" and tensor.ndim == 4 and tensor.shape[1] == 1:
            in_chans = target_shape[1]
            if in_chans != 1:
                tensor = tensor.repeat(1, in_chans, 1, 1) / float(in_chans)
        if tensor.shape != target_shape:
            raise ValueError(
                f"Shape mismatch loading AudioSet key {src_k} -> {dst_k}: "
                f"got {tuple(tensor.shape)}, expected {tuple(target_shape)}"
            )
        mapped_state[dst_k] = tensor

    missing = set(dst_state.keys()) - set(mapped_state.keys())
    if missing:
        raise RuntimeError(
            f"AudioSet checkpoint {repo_id} did not cover all encoder keys; "
            f"missing {len(missing)} keys (sample: {sorted(missing)[:5]})"
        )

    encoder.load_state_dict(mapped_state, strict=True)
    return len(mapped_state)


def load_stage_a_checkpoint(model: nn.Module, ckpt_path: str | Path) -> int:
    """Load fold-invariant Stage-A external SSL backbone weights into `model`."""
    p = Path(ckpt_path)
    if not p.is_file():
        raise FileNotFoundError(f"Stage-A SSL checkpoint not found: {p}")
    raw = torch.load(p, map_location="cpu", weights_only=False)
    state = raw.get("ssl_backbone_state", raw) if isinstance(raw, dict) else raw
    dst = model.state_dict()
    matched = {
        k: v for k, v in state.items() if k in dst and tuple(v.shape) == tuple(dst[k].shape)
    }
    if not matched:
        raise RuntimeError(f"Stage-A checkpoint {p} matched 0 tensors in {type(model).__name__}")
    model.load_state_dict(matched, strict=False)
    print(
        f"[Stage-A] Loaded {len(matched)} external-SSL tensors from {p.name} into {type(model).__name__}",
        flush=True,
    )
    return len(matched)


def extract_ssl_backbone_state(model: nn.Module) -> dict[str, torch.Tensor]:
    """Snapshot pretrained encoder/backbone weights (excluding classification heads)."""
    skip_prefixes = ("binary_head.", "subtype_head.", "quality_head.", "ectopy_head.")
    return {
        k: v.detach().cpu().clone()
        for k, v in model.state_dict().items()
        if not k.startswith(skip_prefixes)
    }


def _sample_2d_block_mask(
    batch_size: int,
    height: int,
    width: int,
    valid_lengths: torch.Tensor,
    *,
    mask_ratio: float,
    patch_h: int = 8,
    patch_w: int = 8,
    device: torch.device,
) -> torch.Tensor:
    """Return boolean mask `(B, 1, H, W)` where True marks masked valid patches."""
    gh = max(1, math.ceil(height / patch_h))
    gw = max(1, math.ceil(width / patch_w))
    grid_mask = torch.rand((batch_size, 1, gh, gw), device=device) < mask_ratio
    full_mask = F.interpolate(grid_mask.float(), size=(height, width), mode="nearest") > 0.5
    valid_t = make_length_mask(valid_lengths, width).to(device).unsqueeze(1).unsqueeze(2)
    return full_mask & valid_t


def _pretrain_2d_masked_spec(
    model: nn.Module,
    loader: DataLoader[WaveformBatch],
    *,
    epochs: int,
    ssl_lr: float,
    weight_decay: float,
    mask_ratio: float,
    grad_clip: float,
    mixed_precision: bool,
    device: torch.device,
    tag: str,
) -> list[float]:
    """Masked Spectrogram Autoencoder pretraining supporting CNN, CardioPHON, and ViT backbones."""
    use_custom_2d = hasattr(model, "encode_masked_2d")
    if use_custom_2d:
        in_ch = int(model.ssl_out_channels)
        out_ch = int(model.ssl_target_channels)
        enc_module = model.backbone if hasattr(model, "backbone") else model.encoder
    else:
        in_ch = int(model.encoder.feature_info.channels()[-1])
        out_ch = 3
        enc_module = model.encoder

    decoder = nn.Sequential(
        nn.Conv2d(in_ch, 256, kernel_size=3, padding=1),
        nn.GELU(),
        nn.Conv2d(256, 128, kernel_size=3, padding=1),
        nn.GELU(),
        nn.Conv2d(128, out_ch, kernel_size=1),
    ).to(device)

    enc_params = [p for p in enc_module.parameters() if p.requires_grad]
    params = enc_params + list(decoder.parameters())
    optimizer = torch.optim.AdamW(params, lr=ssl_lr, weight_decay=weight_decay)
    total_steps = max(1, epochs * len(loader))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=total_steps, eta_min=1e-5
    )

    amp_enabled = mixed_precision and device.type == "cuda"
    use_bf16 = amp_enabled and torch.cuda.is_bf16_supported()
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
    scaler = torch.amp.GradScaler(device.type, enabled=(amp_enabled and not use_bf16))

    frontend = getattr(model, "frontend", None)
    orig_spec_aug = getattr(frontend, "spec_augment", False) if frontend is not None else False
    if frontend is not None and hasattr(frontend, "spec_augment"):
        frontend.spec_augment = False

    losses: list[float] = []
    try:
        enc_module.train()
        decoder.train()
        for epoch in range(1, epochs + 1):
            running = 0.0
            n_batches = 0
            for batch in loader:
                wav = batch.waveforms.to(device, non_blocking=True)
                lens = batch.lengths.to(device, non_blocking=True)

                with torch.no_grad():
                    target_spec, spec_lens = model.extract_clean_spectrogram(wav, lens)
                    t_in = target_spec.shape[-1]
                    if t_in < 64:
                        target_spec = F.pad(target_spec, (0, 64 - t_in))
                    mask = _sample_2d_block_mask(
                        target_spec.shape[0],
                        target_spec.shape[2],
                        target_spec.shape[3],
                        spec_lens,
                        mask_ratio=mask_ratio,
                        device=device,
                    )
                    masked_spec = target_spec.masked_fill(mask, 0.0)

                optimizer.zero_grad(set_to_none=True)
                with torch.amp.autocast(
                    device_type=device.type, dtype=amp_dtype, enabled=amp_enabled
                ):
                    feat_map = (
                        model.encode_masked_2d(masked_spec)
                        if use_custom_2d
                        else model.encoder(masked_spec)[-1]
                    )
                    pred = F.interpolate(
                        decoder(feat_map),
                        size=(target_spec.shape[2], target_spec.shape[3]),
                        mode="bilinear",
                        align_corners=False,
                    )
                    mask_c = mask.expand_as(target_spec).float()
                    denom = mask_c.sum().clamp(min=1.0)
                    diff = (pred.float() - target_spec.float()) * mask_c
                    loss = (diff.pow(2).sum() + 0.5 * diff.abs().sum()) / denom

                if scaler.is_enabled():
                    scaler.scale(loss).backward()
                    scaler.unscale_(optimizer)
                    nn.utils.clip_grad_norm_(params, grad_clip)
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    nn.utils.clip_grad_norm_(params, grad_clip)
                    optimizer.step()
                scheduler.step()
                running += float(loss.item())
                n_batches += 1

            ep_loss = running / max(1, n_batches)
            losses.append(round(ep_loss, 5))
            print(
                f"[{tag}] SSL-2D epoch {epoch:02d}/{epochs:02d} recon_loss={ep_loss:.4f}",
                flush=True,
            )
    finally:
        if frontend is not None and hasattr(frontend, "spec_augment"):
            frontend.spec_augment = orig_spec_aug
    return losses


def _pretrain_1d_masked_envelope(
    model: nn.Module,
    loader: DataLoader[WaveformBatch],
    *,
    epochs: int,
    ssl_lr: float,
    weight_decay: float,
    mask_ratio: float,
    grad_clip: float,
    mixed_precision: bool,
    device: torch.device,
    tag: str,
    channels: int,
) -> list[float]:
    """Masked Multi-Band Envelope pretraining for 1D `WaveformMILNet`."""
    ch = int(channels)
    n_env_ch = model.env_stem.num_env_channels
    decoder = nn.Sequential(
        nn.Conv1d(ch, ch, kernel_size=3, padding=1),
        nn.GELU(),
        nn.Conv1d(ch, n_env_ch, kernel_size=1),
    ).to(device)

    backbone_modules = [
        model.wav_stem,
        model.env_stem,
        model.fuse,
        model.blocks,
        model.rhythm_proj,
        model.gru,
        model.post_norm,
    ]
    params: list[nn.Parameter] = list(decoder.parameters())
    for mod in backbone_modules:
        params.extend([p for p in mod.parameters() if p.requires_grad])

    optimizer = torch.optim.AdamW(params, lr=ssl_lr, weight_decay=weight_decay)
    total_steps = max(1, epochs * len(loader))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=total_steps, eta_min=1e-5
    )

    amp_enabled = mixed_precision and device.type == "cuda"
    use_bf16 = amp_enabled and torch.cuda.is_bf16_supported()
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
    scaler = torch.amp.GradScaler(device.type, enabled=(amp_enabled and not use_bf16))

    losses: list[float] = []
    model.train()
    decoder.train()
    for epoch in range(1, epochs + 1):
        running = 0.0
        n_batches = 0
        for batch in loader:
            wav = batch.waveforms.to(device, non_blocking=True)
            lens = batch.lengths.to(device, non_blocking=True)

            with torch.no_grad():
                target_env, frame_lens = model.extract_target_envelope(wav, lens)
                t_frames = target_env.shape[-1]
                patch_w = 40
                gw = max(1, math.ceil(t_frames / patch_w))
                grid = torch.rand((wav.shape[0], 1, gw), device=device) < mask_ratio
                span_mask = F.interpolate(grid.float(), size=t_frames, mode="nearest") > 0.5
                valid_f = make_length_mask(frame_lens, t_frames).to(device).unsqueeze(1)
                frame_mask_bool = span_mask & valid_f
                sample_mask_bool = (
                    F.interpolate(
                        frame_mask_bool.float(), size=wav.shape[1], mode="nearest"
                    ).squeeze(1)
                    > 0.5
                )
                masked_wav = wav.masked_fill(sample_mask_bool, 0.0)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_enabled):
                rhythm_seq, _ = model.encode_rhythm_sequence(masked_wav, lens)
                pred_env = F.interpolate(
                    decoder(rhythm_seq),
                    size=target_env.shape[-1],
                    mode="linear",
                    align_corners=False,
                )
                mask_f = frame_mask_bool.expand_as(target_env).float()
                denom = mask_f.sum().clamp(min=1.0)
                diff = (pred_env.float() - target_env.float()) * mask_f
                loss = (diff.pow(2).sum() + 0.5 * diff.abs().sum()) / denom

            if scaler.is_enabled():
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(params, grad_clip)
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                nn.utils.clip_grad_norm_(params, grad_clip)
                optimizer.step()
            scheduler.step()
            running += float(loss.item())
            n_batches += 1

        ep_loss = running / max(1, n_batches)
        losses.append(round(ep_loss, 5))
        print(
            f"[{tag}] SSL-1D epoch {epoch:02d}/{epochs:02d} recon_loss={ep_loss:.4f}",
            flush=True,
        )
    return losses


def run_masked_ssl_on_loader(
    model: nn.Module,
    loader: DataLoader[WaveformBatch],
    cfg: ExperimentConfig,
    device: torch.device,
    *,
    epochs: int,
    ssl_lr: float,
    tag: str,
) -> list[float]:
    """Dispatch 2D or 1D masked reconstruction SSL on `loader`."""
    if epochs <= 0:
        return []
    if hasattr(model, "extract_clean_spectrogram") and (
        hasattr(model, "encoder") or hasattr(model, "encode_masked_2d")
    ):
        return _pretrain_2d_masked_spec(
            model,
            loader,
            epochs=epochs,
            ssl_lr=ssl_lr,
            weight_decay=cfg.optim.weight_decay,
            mask_ratio=cfg.optim.ssl_mask_ratio,
            grad_clip=cfg.optim.grad_clip,
            mixed_precision=cfg.optim.mixed_precision,
            device=device,
            tag=tag,
        )
    if hasattr(model, "extract_target_envelope") and hasattr(model, "encode_rhythm_sequence"):
        return _pretrain_1d_masked_envelope(
            model,
            loader,
            epochs=epochs,
            ssl_lr=ssl_lr,
            weight_decay=cfg.optim.weight_decay,
            mask_ratio=cfg.optim.ssl_mask_ratio,
            grad_clip=cfg.optim.grad_clip,
            mixed_precision=cfg.optim.mixed_precision,
            device=device,
            tag=tag,
            channels=cfg.model.channels,
        )
    raise TypeError(f"Model {type(model).__name__} does not support masked SSL pretraining")


def run_fold_masked_ssl_pretrain(
    model: nn.Module,
    loader: DataLoader[WaveformBatch],
    cfg: ExperimentConfig,
    device: torch.device,
    *,
    fold_name: str,
) -> list[float]:
    """Run leak-free Stage-B per-fold unlabeled masked reconstruction pretraining on `trn_sub`."""
    if cfg.model.stage_a_ckpt:
        load_stage_a_checkpoint(model, cfg.model.stage_a_ckpt)
    elif cfg.data.external_ssl_parquet and cfg.optim.stage_a_ssl_epochs > 0:
        ext_ds = ExternalSSLWaveformDataset(
            cfg.data.external_ssl_parquet,
            sample_rate=cfg.data.sample_rate,
            window_seconds=cfg.data.train_window_seconds,
            augment=True,
            seed=cfg.seed,
        )
        ext_loader = DataLoader(
            ext_ds,
            batch_size=cfg.data.batch_size,
            shuffle=True,
            num_workers=cfg.data.num_workers,
            collate_fn=masked_waveform_collate,
            pin_memory=(device.type == "cuda"),
            drop_last=(len(ext_ds) > cfg.data.batch_size),
        )
        run_masked_ssl_on_loader(
            model,
            ext_loader,
            cfg,
            device,
            epochs=cfg.optim.stage_a_ssl_epochs,
            ssl_lr=cfg.optim.ssl_lr,
            tag=f"{fold_name}:StageA",
        )

    return run_masked_ssl_on_loader(
        model,
        loader,
        cfg,
        device,
        epochs=cfg.optim.ssl_epochs,
        ssl_lr=cfg.optim.ssl_lr,
        tag=fold_name,
    )


def main(argv: list[str] | None = None) -> int:
    """Standalone Stage-A External SSL Pretraining runner (fold-invariant, saves `stage_a_*.pt`)."""
    from heartsounds.models.registry import build_model

    parser = argparse.ArgumentParser(description="Run fold-invariant Stage-A external SSL pretraining.")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--external-parquet", type=str, required=True)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--max-records", type=int, default=16000)
    parser.add_argument("--output-ckpt", type=Path, required=True)
    parser.add_argument("overrides", nargs="*")
    args = parser.parse_args(argv)

    cfg = load_experiment_config(args.config, overrides=args.overrides)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(cfg.seed)

    model = build_model(cfg.model).to(device)
    ds = ExternalSSLWaveformDataset(
        args.external_parquet,
        sample_rate=cfg.data.sample_rate,
        window_seconds=cfg.data.train_window_seconds,
        augment=True,
        max_records=args.max_records,
        seed=cfg.seed,
    )
    loader = DataLoader(
        ds,
        batch_size=cfg.data.batch_size,
        shuffle=True,
        num_workers=cfg.data.num_workers,
        collate_fn=masked_waveform_collate,
        pin_memory=(device.type == "cuda"),
        drop_last=(len(ds) > cfg.data.batch_size),
    )
    print(
        f"[Stage-A] Pretraining {cfg.model.name} ({cfg.model.backbone}) on {len(ds)} external clips "
        f"for {args.epochs} epochs on {device}...",
        flush=True,
    )
    losses = run_masked_ssl_on_loader(
        model,
        loader,
        cfg,
        device,
        epochs=args.epochs,
        ssl_lr=cfg.optim.ssl_lr,
        tag="StageA",
    )
    payload = {
        "model_name": cfg.model.name,
        "backbone": cfg.model.backbone,
        "epochs": args.epochs,
        "n_records": len(ds),
        "losses": losses,
        "ssl_backbone_state": extract_ssl_backbone_state(model),
    }
    args.output_ckpt.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, args.output_ckpt)
    print(f"[Stage-A] Saved checkpoint -> {args.output_ckpt}", flush=True)

    cedar_out = os.environ.get("CEDAR_OUTPUTS_DIR")
    if cedar_out:
        c_dst = Path(cedar_out) / args.output_ckpt.name
        if c_dst.resolve() != args.output_ckpt.resolve():
            c_dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(args.output_ckpt, c_dst)
            print(f"[Stage-A] Copied checkpoint -> {c_dst}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
