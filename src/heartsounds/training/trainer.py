"""Single-fold PyTorch trainer with bf16 AMP, multi-task aux cotraining, P6 synth, and SIGTERM safety."""

from __future__ import annotations

import copy
import glob
import math
import os
import signal
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import average_precision_score, roc_auc_score
from torch.utils.data import DataLoader, WeightedRandomSampler

from heartsounds.config import ExperimentConfig
from heartsounds.data.external_datasets import AuxCotrainDataset, collate_aux_cotrain
from heartsounds.data.synth_arrhythmia import build_fold_synthetic_home_abnormals
from heartsounds.data.torch_dataset import (
    HeartSoundsDataset,
    WaveformBatch,
    masked_waveform_collate,
)
from heartsounds.models.losses import CompositeDopplerLoss
from heartsounds.models.pretrain import load_stage_a_checkpoint, run_fold_masked_ssl_pretrain
from heartsounds.models.registry import build_model

OVERSAMPLE_FACTOR = 3.0

_STOP_REQUESTED = False


def _on_sigterm(signum: int, frame: object) -> None:
    global _STOP_REQUESTED
    _STOP_REQUESTED = True
    print(f"[SIGTERM] Received signal {signum}; will checkpoint and exit 143...", flush=True)


def register_sigterm_handler() -> None:
    """Register Cedar preemption SIGTERM handler when running in main thread."""
    global _STOP_REQUESTED
    _STOP_REQUESTED = False
    try:
        signal.signal(signal.SIGTERM, _on_sigterm)
    except ValueError:
        pass


def is_stop_requested() -> bool:
    return _STOP_REQUESTED


def request_stop_for_test() -> None:
    global _STOP_REQUESTED
    _STOP_REQUESTED = True


def clear_stop_for_test() -> None:
    global _STOP_REQUESTED
    _STOP_REQUESTED = False


@dataclass(frozen=True)
class FoldTrainOutput:
    """Best validation metrics, state_dict, and out-of-fold validation predictions."""

    fold_name: str
    best_epoch: int
    best_val_roc_auc: float
    best_val_pr_auc: float
    best_val_youden_j: float
    val_probs: np.ndarray
    history: list[dict[str, float]]
    best_state_dict: dict[str, torch.Tensor]
    val_quality: np.ndarray | None = None


def _max_youden_j(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    from sklearn.metrics import roc_curve

    if len(np.unique(y_true)) < 2:
        return 0.0
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    return float(np.max(tpr - fpr))


def _apply_waveform_mixup(
    waveforms: torch.Tensor,
    lengths: torch.Tensor,
    labels: torch.Tensor,
    alpha: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if alpha <= 0.0 or waveforms.shape[0] < 2:
        return waveforms, lengths, labels
    lam = float(np.random.beta(alpha, alpha))
    lam = max(lam, 1.0 - lam)
    perm = torch.randperm(waveforms.shape[0], device=waveforms.device)
    mixed_wav = lam * waveforms + (1.0 - lam) * waveforms[perm]
    mixed_len = torch.maximum(lengths, lengths[perm])
    mixed_lbl = lam * labels + (1.0 - lam) * labels[perm]
    return mixed_wav, mixed_len, mixed_lbl


def _build_optimizer(model: nn.Module, cfg: ExperimentConfig) -> torch.optim.Optimizer:
    backbone_params: list[nn.Parameter] = []
    head_params: list[nn.Parameter] = []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if name.startswith(("encoder.", "backbone.")):
            backbone_params.append(param)
        else:
            head_params.append(param)

    groups = [{"params": head_params, "lr": cfg.optim.lr}]
    if backbone_params:
        groups.append(
            {
                "params": backbone_params,
                "lr": cfg.optim.lr * cfg.optim.backbone_lr_scale,
            }
        )
    return torch.optim.AdamW(groups, weight_decay=cfg.optim.weight_decay)


@torch.no_grad()
def predict_loader(
    model: nn.Module,
    loader: DataLoader[WaveformBatch],
    device: torch.device,
    *,
    prior_logit_offset: float = 0.0,
    use_amp: bool = True,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Run deterministic full-recording inference, returning `(probs, y_true, recording_ids)`."""
    probs, y_true, ids, _ = predict_loader_with_aux(
        model, loader, device, prior_logit_offset=prior_logit_offset, use_amp=use_amp
    )
    return probs, y_true, ids


@torch.no_grad()
def predict_loader_with_aux(
    model: nn.Module,
    loader: DataLoader[WaveformBatch],
    device: torch.device,
    *,
    prior_logit_offset: float = 0.0,
    use_amp: bool = True,
) -> tuple[np.ndarray, np.ndarray, list[str], np.ndarray | None]:
    """Run deterministic full-recording inference, also returning optional `pred_quality`."""
    model.eval()
    all_probs: list[np.ndarray] = []
    all_targets: list[np.ndarray] = []
    all_ids: list[str] = []
    all_quals: list[np.ndarray] = []

    amp_enabled = use_amp and device.type == "cuda"
    amp_dtype = (
        torch.bfloat16 if (amp_enabled and torch.cuda.is_bf16_supported()) else torch.float16
    )

    for batch in loader:
        wav = batch.waveforms.to(device, non_blocking=True)
        lens = batch.lengths.to(device, non_blocking=True)
        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_enabled):
            out = model(wav, lens)
            logits = out["logits"].float() - prior_logit_offset
            probs = torch.sigmoid(logits)
            if "quality_logits" in out:
                all_quals.append(torch.sigmoid(out["quality_logits"].float()).cpu().numpy())
        all_probs.append(probs.cpu().numpy())
        all_targets.append(batch.labels.numpy())
        all_ids.extend(batch.recording_ids)

    qual_arr = np.concatenate(all_quals, axis=0) if all_quals else None
    return (
        np.concatenate(all_probs, axis=0),
        np.concatenate(all_targets, axis=0),
        all_ids,
        qual_arr,
    )


def _load_dsp_quality_lookup(cfg: ExperimentConfig) -> dict[str, float]:
    """Load in-domain continuous periodicity quality lookup `recording_id -> [0, 1]`."""
    cand = (
        Path(cfg.data.dsp_features_parquet)
        if cfg.data.dsp_features_parquet
        else (Path(cfg.data.data_dir) / "dsp_features.parquet")
    )
    if not cand.is_file():
        return {}
    ddf = pd.read_parquet(cand)
    if "recording_id" not in ddf.columns or "quality_r_peak_mean" not in ddf.columns:
        return {}
    r_peak = ddf["quality_r_peak_mean"].to_numpy(dtype=np.float64)
    drop = (
        ddf["waveform_dropout_frac"].to_numpy(dtype=np.float64)
        if "waveform_dropout_frac" in ddf.columns
        else np.zeros_like(r_peak)
    )
    q = np.clip(r_peak * (1.0 - 0.5 * np.clip(drop, 0.0, 1.0)), 0.0, 1.0)
    return dict(zip(ddf["recording_id"].astype(str).tolist(), q.tolist(), strict=False))


def _load_latest_epoch_ckpt(
    ckpt_dir: Path | None, fold_name: str
) -> dict[str, object] | None:
    if ckpt_dir is None or not ckpt_dir.is_dir():
        return None
    paths = sorted(glob.glob(str(ckpt_dir / f"ckpt-{fold_name}-ep*.pt")))
    for p in reversed(paths):
        try:
            return torch.load(p, map_location="cpu", weights_only=False)
        except Exception:
            continue
    return None


def _save_epoch_ckpt(
    ckpt_dir: Path | None,
    fold_name: str,
    epoch: int,
    payload: dict[str, object],
) -> None:
    """Write an immutable epoch checkpoint (never overwriting in place on bucket mounts)."""
    if ckpt_dir is None:
        return
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    dst = ckpt_dir / f"ckpt-{fold_name}-ep{epoch:03d}.pt"
    if not dst.exists():
        torch.save(payload, dst)
    # Prune older checkpoints beyond newest 2
    old_paths = sorted(glob.glob(str(ckpt_dir / f"ckpt-{fold_name}-ep*.pt")))[:-2]
    for old_p in old_paths:
        try:
            os.remove(old_p)
        except OSError:
            pass


def train_single_fold(
    cfg: ExperimentConfig,
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    *,
    fold_name: str,
    device: torch.device,
    seed: int,
    ckpt_dir: Path | None = None,
) -> FoldTrainOutput:
    """Train one CV fold and return the best checkpoint + calibrated validation predictions."""
    torch.manual_seed(seed)
    np.random.seed(seed)

    # P6: Fold-isolated physics-warped synthetic home-phone arrhythmia augmentation on train_df ONLY
    eff_train_df = (
        build_fold_synthetic_home_abnormals(
            train_df,
            synth_fraction=cfg.data.synth_arrhythmia_prob,
            templates_path=cfg.data.synth_templates_path,
            sample_rate=cfg.data.sample_rate,
            seed=seed + 313,
        )
        if cfg.data.synth_arrhythmia_prob > 0.0
        else train_df
    )

    train_ds = HeartSoundsDataset(
        eff_train_df,
        sample_rate=cfg.data.sample_rate,
        window_seconds=cfg.data.train_window_seconds,
        is_train=True,
        augment=cfg.data.augment,
        crops_per_recording=cfg.data.crops_per_recording_epoch,
        seed=seed,
    )
    val_ds = HeartSoundsDataset(
        val_df,
        sample_rate=cfg.data.sample_rate,
        is_train=False,
        augment=False,
        seed=seed,
    )

    base_labels = np.tile(train_ds.labels, train_ds.crops_per_recording)
    sample_weights = np.where(base_labels > 0.5, OVERSAMPLE_FACTOR, 1.0)
    sampler = WeightedRandomSampler(
        weights=torch.from_numpy(sample_weights).double(),
        num_samples=len(sample_weights),
        replacement=True,
    )
    prior_offset = math.log(OVERSAMPLE_FACTOR)

    train_loader = DataLoader(
        train_ds,
        batch_size=cfg.data.batch_size,
        sampler=sampler,
        num_workers=cfg.data.num_workers,
        collate_fn=masked_waveform_collate,
        pin_memory=(device.type == "cuda"),
        drop_last=(len(train_ds) > cfg.data.batch_size),
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=cfg.data.eval_batch_size,
        shuffle=False,
        num_workers=cfg.data.num_workers,
        collate_fn=masked_waveform_collate,
        pin_memory=(device.type == "cuda"),
    )

    aux_loader = None
    if cfg.data.aux_cotrain_parquet and (
        cfg.optim.aux_quality_weight > 0.0 or cfg.optim.aux_ectopy_weight > 0.0
    ):
        aux_ds = AuxCotrainDataset(
            cfg.data.aux_cotrain_parquet,
            sample_rate=cfg.data.sample_rate,
            window_seconds=min(16.0, cfg.data.train_window_seconds),
            augment=True,
            seed=seed + 59,
        )
        if len(aux_ds) > 0:
            aux_loader = DataLoader(
                aux_ds,
                batch_size=max(8, cfg.data.batch_size // 2),
                shuffle=True,
                num_workers=max(0, cfg.data.num_workers // 2),
                collate_fn=collate_aux_cotrain,
                pin_memory=(device.type == "cuda"),
                drop_last=(len(aux_ds) > cfg.data.batch_size),
            )

    dsp_qual_map = _load_dsp_quality_lookup(cfg) if cfg.model.aux_quality_head else {}

    model = build_model(cfg.model).to(device)
    resumed = _load_latest_epoch_ckpt(ckpt_dir, fold_name)

    if resumed is None:
        if cfg.optim.ssl_epochs > 0 or cfg.optim.stage_a_ssl_epochs > 0:
            ssl_ds = HeartSoundsDataset(
                train_df,  # Unlabeled Stage-B SSL runs on clean real training waveforms
                sample_rate=cfg.data.sample_rate,
                window_seconds=cfg.data.train_window_seconds,
                is_train=True,
                augment=cfg.data.augment,
                crops_per_recording=1,
                seed=seed + 17,
            )
            ssl_loader = DataLoader(
                ssl_ds,
                batch_size=cfg.data.batch_size,
                shuffle=True,
                num_workers=cfg.data.num_workers,
                collate_fn=masked_waveform_collate,
                pin_memory=(device.type == "cuda"),
                drop_last=(len(ssl_ds) > cfg.data.batch_size),
            )
            run_fold_masked_ssl_pretrain(model, ssl_loader, cfg, device, fold_name=fold_name)
        elif cfg.model.stage_a_ckpt:
            load_stage_a_checkpoint(model, cfg.model.stage_a_ckpt)

    optimizer = _build_optimizer(model, cfg)

    n_pos = max(1, int((eff_train_df["curated_label"] == 1).sum()))
    n_neg = max(1, int((eff_train_df["curated_label"] == 0).sum()))
    effective_pos_ratio = max(1.0, (n_neg / n_pos) / OVERSAMPLE_FACTOR)
    pos_weight = 1.0 + cfg.optim.pos_weight_scale * (math.sqrt(effective_pos_ratio) - 1.0)

    criterion = CompositeDopplerLoss(
        focal_gamma=cfg.optim.focal_gamma,
        pos_weight=pos_weight,
        auc_weight=cfg.optim.auc_loss_weight,
        subtype_weight=cfg.optim.subtype_loss_weight,
        aux_quality_weight=cfg.optim.aux_quality_weight,
        aux_ectopy_weight=cfg.optim.aux_ectopy_weight,
    )

    total_steps = max(1, cfg.optim.epochs * len(train_loader))
    warmup_steps = cfg.optim.warmup_epochs * len(train_loader)

    def lr_lambda(step: int) -> float:
        if warmup_steps > 0 and step < warmup_steps:
            return float(step + 1) / float(max(1, warmup_steps))
        progress = (step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return 0.02 + 0.98 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    amp_enabled = cfg.optim.mixed_precision and device.type == "cuda"
    use_bf16 = amp_enabled and torch.cuda.is_bf16_supported()
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
    scaler = torch.amp.GradScaler(device.type, enabled=(amp_enabled and not use_bf16))

    start_epoch = 1
    best_score = -1.0
    best_epoch = 0
    best_roc = 0.0
    best_pr = 0.0
    best_j = 0.0
    best_probs = np.zeros(len(val_df), dtype=np.float64)
    best_qual: np.ndarray | None = None
    best_state = copy.deepcopy(model.state_dict())
    history: list[dict[str, float]] = []
    epochs_without_improvement = 0

    if resumed is not None:
        model.load_state_dict(resumed["model_state"])  # type: ignore[arg-type]
        optimizer.load_state_dict(resumed["optim_state"])  # type: ignore[arg-type]
        scheduler.load_state_dict(resumed["sched_state"])  # type: ignore[arg-type]
        start_epoch = int(resumed["epoch"]) + 1  # type: ignore[arg-type]
        best_score = float(resumed["best_score"])  # type: ignore[arg-type]
        best_epoch = int(resumed["best_epoch"])  # type: ignore[arg-type]
        best_roc = float(resumed["best_roc"])  # type: ignore[arg-type]
        best_pr = float(resumed["best_pr"])  # type: ignore[arg-type]
        best_j = float(resumed["best_j"])  # type: ignore[arg-type]
        best_probs = np.asarray(resumed["best_probs"], dtype=np.float64)
        best_qual = (
            np.asarray(resumed["best_qual"], dtype=np.float64)
            if resumed.get("best_qual") is not None
            else None
        )
        best_state = resumed["best_state"]  # type: ignore[assignment]
        history = list(resumed["history"])  # type: ignore[arg-type]
        epochs_without_improvement = int(resumed["epochs_without_improvement"])  # type: ignore[arg-type]
        print(f"[{fold_name}] Resumed from preemption checkpoint at epoch {start_epoch}", flush=True)

    aux_iter = iter(aux_loader) if aux_loader is not None else None

    for epoch in range(start_epoch, cfg.optim.epochs + 1):
        model.train()
        running_loss = 0.0
        n_batches = 0

        for step_idx, batch in enumerate(train_loader):
            if is_stop_requested():
                _save_epoch_ckpt(
                    ckpt_dir,
                    fold_name,
                    max(0, epoch - 1),
                    {
                        "epoch": max(0, epoch - 1),
                        "model_state": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                        "optim_state": optimizer.state_dict(),
                        "sched_state": scheduler.state_dict(),
                        "best_score": best_score,
                        "best_epoch": best_epoch,
                        "best_roc": best_roc,
                        "best_pr": best_pr,
                        "best_j": best_j,
                        "best_probs": best_probs,
                        "best_qual": best_qual,
                        "best_state": best_state,
                        "history": history,
                        "epochs_without_improvement": epochs_without_improvement,
                    },
                )
                print(f"[{fold_name}] Saved preemption checkpoint; exiting 143", flush=True)
                sys.exit(143)

            wav = batch.waveforms.to(device, non_blocking=True)
            lens = batch.lengths.to(device, non_blocking=True)
            lbl = batch.labels.to(device, non_blocking=True)
            sub = batch.subtypes.to(device, non_blocking=True)

            q_targets: torch.Tensor | None = None
            if dsp_qual_map:
                q_vals = [
                    dsp_qual_map.get(rid.split("__synth_")[0], -1.0)
                    for rid in batch.recording_ids
                ]
                q_targets = torch.tensor(q_vals, dtype=torch.float32, device=device)

            use_mix = cfg.optim.mixup_alpha > 0.0 and (np.random.random() < 0.4)
            if use_mix:
                wav, lens, lbl_used = _apply_waveform_mixup(wav, lens, lbl, cfg.optim.mixup_alpha)
                sub_used = None
                q_targets = None
            else:
                lbl_used = lbl
                sub_used = sub

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_enabled):
                out = model(wav, lens)
                loss = criterion(
                    out["logits"].float(),
                    lbl_used.float(),
                    out["subtype_logits"].float() if sub_used is not None else None,
                    sub_used,
                    quality_logits=(
                        out["quality_logits"].float() if "quality_logits" in out else None
                    ),
                    quality_targets=q_targets,
                )

                # Multi-task external quality/ectopy cotraining every 2 steps
                if aux_loader is not None and (step_idx % 2 == 0):
                    try:
                        assert aux_iter is not None
                        awav, alen, aqual, aecto = next(aux_iter)
                    except StopIteration:
                        aux_iter = iter(aux_loader)
                        awav, alen, aqual, aecto = next(aux_iter)
                    awav = awav.to(device, non_blocking=True)
                    alen = alen.to(device, non_blocking=True)
                    aqual = aqual.to(device, non_blocking=True)
                    aecto = aecto.to(device, non_blocking=True)
                    aout = model(awav, alen)
                    aux_loss = wav.new_zeros(())
                    if cfg.optim.aux_quality_weight > 0.0 and "quality_logits" in aout:
                        vq = aqual >= 0.0
                        if bool(vq.any()):
                            qp = torch.sigmoid(aout["quality_logits"].float()[vq])
                            aux_loss = aux_loss + cfg.optim.aux_quality_weight * (
                                nn.functional.smooth_l1_loss(qp, aqual[vq], beta=0.1)
                            )
                    if cfg.optim.aux_ectopy_weight > 0.0 and "ectopy_logits" in aout:
                        ve = aecto >= 0.0
                        if bool(ve.any()):
                            aux_loss = aux_loss + cfg.optim.aux_ectopy_weight * (
                                nn.functional.binary_cross_entropy_with_logits(
                                    aout["ectopy_logits"].float()[ve], aecto[ve]
                                )
                            )
                    loss = loss + aux_loss

            if scaler.is_enabled():
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(model.parameters(), cfg.optim.grad_clip)
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), cfg.optim.grad_clip)
                optimizer.step()

            scheduler.step()
            running_loss += float(loss.item())
            n_batches += 1

        val_probs, val_y, _, val_qual = predict_loader_with_aux(
            model,
            val_loader,
            device,
            prior_logit_offset=prior_offset,
            use_amp=cfg.optim.mixed_precision,
        )
        roc_auc = float(roc_auc_score(val_y, val_probs)) if len(np.unique(val_y)) > 1 else 0.5
        pr_auc = (
            float(average_precision_score(val_y, val_probs)) if len(np.unique(val_y)) > 1 else 0.0
        )
        youden_j = _max_youden_j(val_y, val_probs)
        composite = 0.5 * roc_auc + 0.5 * pr_auc
        train_loss = running_loss / max(1, n_batches)

        rec = {
            "epoch": float(epoch),
            "train_loss": round(train_loss, 5),
            "val_roc_auc": round(roc_auc, 5),
            "val_pr_auc": round(pr_auc, 5),
            "val_max_youden_j": round(youden_j, 5),
        }
        history.append(rec)
        print(
            f"[{fold_name}] epoch {epoch:02d}/{cfg.optim.epochs:02d} "
            f"loss={train_loss:.4f} roc_auc={roc_auc:.4f} pr_auc={pr_auc:.4f} youden_j={youden_j:.4f}",
            flush=True,
        )

        if composite > best_score:
            best_score = composite
            best_epoch = epoch
            best_roc = roc_auc
            best_pr = pr_auc
            best_j = youden_j
            best_probs = val_probs
            best_qual = val_qual
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1

        if ckpt_dir is not None and (epoch % 5 == 0 or is_stop_requested()):
            _save_epoch_ckpt(
                ckpt_dir,
                fold_name,
                epoch,
                {
                    "epoch": epoch,
                    "model_state": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                    "optim_state": optimizer.state_dict(),
                    "sched_state": scheduler.state_dict(),
                    "best_score": best_score,
                    "best_epoch": best_epoch,
                    "best_roc": best_roc,
                    "best_pr": best_pr,
                    "best_j": best_j,
                    "best_probs": best_probs,
                    "best_qual": best_qual,
                    "best_state": best_state,
                    "history": history,
                    "epochs_without_improvement": epochs_without_improvement,
                },
            )
            if is_stop_requested():
                print(f"[{fold_name}] Saved epoch-{epoch} checkpoint on SIGTERM; exiting 143", flush=True)
                sys.exit(143)

        if (
            cfg.optim.early_stopping_patience > 0
            and epochs_without_improvement >= cfg.optim.early_stopping_patience
        ):
            print(
                f"[{fold_name}] Early stopping at epoch {epoch} (best={best_epoch})",
                flush=True,
            )
            break

    return FoldTrainOutput(
        fold_name=fold_name,
        best_epoch=best_epoch,
        best_val_roc_auc=best_roc,
        best_val_pr_auc=best_pr,
        best_val_youden_j=best_j,
        val_probs=best_probs,
        history=history,
        best_state_dict=best_state,
        val_quality=best_qual,
    )
