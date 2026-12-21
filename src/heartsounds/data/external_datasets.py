"""External dataset standardization (4,000 Hz mono float32 Parquet) and SSL loader helpers.

Supports:
- P1: Venous Gas Emboli (VGE) Precordial & Subclavian CW Doppler (Zenodo 16877955, CC0)
- P2: Open Fetal/Vascular Doppler (`fhr_dus1`, `NInFEA`, optional 2026-27 `1d_dus`) + Multi-Corpus Quality
- P3: Pooled Cardiac PCG (`CirCor 4kHz`, `CinC 2016`, `EPHNOGRAM`, `SUFHSDB` fPCG, `ZCHSound`, `PASCAL`)
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.signal
import torch
from torch.utils.data import Dataset

from heartsounds.data.augment import augment_waveform, normalize_waveform

EXTERNAL_WAVEFORM_COLUMNS: tuple[str, ...] = (
    "recording_id",
    "source_dataset",
    "modality",
    "speed_shift_mode",
    "quality_label",
    "ectopy_label",
    "duration_s",
    "samples",
)


def resample_to_target_sr(
    samples: np.ndarray,
    orig_sr: int,
    target_sr: int = 4000,
) -> np.ndarray:
    """Anti-aliased polyphase resampling to mono `float32` at `target_sr`."""
    arr = np.asarray(samples, dtype=np.float32)
    if arr.ndim == 2:
        # Convert multi-channel audio to mono by averaging channels
        if arr.shape[0] <= 8 and arr.shape[0] < arr.shape[1]:
            arr = np.mean(arr, axis=0, dtype=np.float32)
        else:
            arr = np.mean(arr, axis=1, dtype=np.float32)
    arr = np.nan_to_num(arr.reshape(-1), nan=0.0, posinf=0.0, neginf=0.0)
    if arr.size == 0 or orig_sr <= 0:
        return np.zeros(0, dtype=np.float32)
    if int(orig_sr) == int(target_sr):
        return arr.astype(np.float32, copy=False)

    gcd = math.gcd(int(orig_sr), int(target_sr))
    up = int(target_sr) // gcd
    down = int(orig_sr) // gcd
    # Cap huge prime ratios cleanly with linear interpolation fallback after lowpass
    if up > 512 or down > 512:
        n_out = max(1, int(round(arr.size * float(target_sr) / float(orig_sr))))
        nyq_ratio = min(0.95, float(target_sr) / float(orig_sr))
        if nyq_ratio < 0.95 and arr.size > 32:
            sos = scipy.signal.butter(4, nyq_ratio, btype="low", output="sos")
            arr = scipy.signal.sosfiltfilt(sos, arr).astype(np.float32)
        xp = np.linspace(0.0, 1.0, arr.size, dtype=np.float32)
        xq = np.linspace(0.0, 1.0, n_out, dtype=np.float32)
        return np.interp(xq, xp, arr).astype(np.float32)
    return scipy.signal.resample_poly(arr, up, down).astype(np.float32)


def slice_waveform_windows(
    samples_4k: np.ndarray,
    *,
    sample_rate: int = 4000,
    min_seconds: float = 3.0,
    max_window_seconds: float = 22.0,
    max_windows_per_file: int = 6,
) -> list[np.ndarray]:
    """Slice long external recordings into normalized `4 kHz` windows suitable for SSL/cotraining."""
    min_len = int(round(min_seconds * sample_rate))
    win_len = int(round(max_window_seconds * sample_rate))
    if samples_4k.size < min_len:
        return []
    # Reject completely dead / flatline clips
    if float(np.std(samples_4k)) < 1e-6:
        return []
    if samples_4k.size <= win_len:
        return [normalize_waveform(samples_4k)]

    n_possible = max(1, samples_4k.size // win_len)
    n_take = min(max_windows_per_file, n_possible)
    starts = np.linspace(0, samples_4k.size - win_len, num=n_take, dtype=int)
    out: list[np.ndarray] = []
    for st in starts:
        seg = samples_4k[int(st) : int(st) + win_len]
        if float(np.std(seg)) >= 1e-6:
            out.append(normalize_waveform(seg))
    return out


def validate_external_waveform_df(df: pd.DataFrame) -> pd.DataFrame:
    """Validate standardized external waveform DataFrame contract."""
    missing = [c for c in EXTERNAL_WAVEFORM_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"ExternalWaveformTable missing columns {missing}")
    if df["recording_id"].duplicated().any():
        raise ValueError("ExternalWaveformTable contains duplicate recording_id values")
    return df.loc[:, list(EXTERNAL_WAVEFORM_COLUMNS)]


def apply_domain_speed_shift(
    wav: np.ndarray,
    speed_shift_mode: str,
    rng: np.random.Generator,
    *,
    sample_rate: int = 4000,
) -> np.ndarray:
    """Shift adult cardiac cycle rates (`55-95 BPM`) into fetal band (`110-210 BPM`) during SSL."""
    if wav.size < sample_rate:
        return wav
    mode = str(speed_shift_mode).strip().lower()
    if mode == "adult_to_fetal":
        # Keep 20% unshifted so maternal-rate flow (55-95 BPM) is also modeled
        if rng.random() < 0.80:
            rate = float(rng.uniform(1.40, 2.30))
        else:
            rate = float(rng.uniform(0.95, 1.15))
    elif mode == "mild_shift":
        rate = float(rng.uniform(1.00, 1.65)) if rng.random() < 0.65 else 1.0
    else:
        return wav

    if abs(rate - 1.0) < 0.03:
        return wav
    new_len = max(sample_rate, int(round(wav.size / rate)))
    xp = np.linspace(0.0, 1.0, wav.size, dtype=np.float32)
    xq = np.linspace(0.0, 1.0, new_len, dtype=np.float32)
    shifted = np.interp(xq, xp, wav).astype(np.float32)
    return normalize_waveform(shifted)


class ExternalSSLWaveformDataset(Dataset[tuple[np.ndarray, float, int, str, str, str, str]]):
    """Unlabeled external audio dataset emitting `HeartSoundsDataset`-compatible tuples for Stage-A SSL."""

    def __init__(
        self,
        parquet_paths: str | Path | list[str | Path],
        *,
        sample_rate: int = 4000,
        window_seconds: float = 20.0,
        augment: bool = True,
        max_records: int | None = None,
        seed: int = 42,
    ) -> None:
        if isinstance(parquet_paths, (str, Path)):
            raw_str = str(parquet_paths)
            paths = [Path(p.strip()) for p in raw_str.split(",") if p.strip()]
        else:
            paths = [Path(p) for p in parquet_paths]

        frames = [pd.read_parquet(p) for p in paths]
        df = pd.concat(frames, ignore_index=True)
        if max_records is not None and len(df) > max_records:
            df = df.sample(n=max_records, random_state=seed).reset_index(drop=True)

        self.sample_rate = int(sample_rate)
        self.window_samples = int(round(window_seconds * sample_rate))
        self.augment = bool(augment)
        self._base_seed = int(seed)

        self.recording_ids = df["recording_id"].astype(str).tolist()
        self.sources = df["source_dataset"].astype(str).tolist()
        self.shift_modes = df["speed_shift_mode"].astype(str).tolist()
        self.quality_labels = df["quality_label"].to_numpy(dtype=np.float32)
        self.ectopy_labels = df["ectopy_label"].to_numpy(dtype=np.float32)
        self.waveforms = [
            normalize_waveform(np.asarray(s, dtype=np.float32)) for s in df["samples"]
        ]

    def __len__(self) -> int:
        return len(self.waveforms)

    def __getitem__(self, index: int) -> tuple[np.ndarray, float, int, str, str, str, str]:
        rng = np.random.default_rng(
            self._base_seed + index * 104729 + np.random.randint(0, 1_000_000)
        )
        wav = self.waveforms[index]
        # Apply speed shift BEFORE cropping so shifted clips still fill up to window_samples
        wav = apply_domain_speed_shift(
            wav, self.shift_modes[index], rng, sample_rate=self.sample_rate
        )
        if wav.size > self.window_samples:
            start = int(rng.integers(0, wav.size - self.window_samples + 1))
            wav = wav[start : start + self.window_samples]
        if self.augment:
            wav = augment_waveform(wav, rng, sample_rate=self.sample_rate)

        return (
            wav,
            0.0,
            0,
            self.recording_ids[index],
            "external_ssl",
            self.sources[index],
            "NORMAL",
        )


class AuxCotrainDataset(Dataset[tuple[torch.Tensor, int, float, float]]):
    """External quality/ectopy auxiliary cotraining dataset (`(wav, valid_len, qual, ectopy)`)."""

    def __init__(
        self,
        parquet_paths: str | Path,
        *,
        sample_rate: int = 4000,
        window_seconds: float = 16.0,
        augment: bool = True,
        seed: int = 101,
    ) -> None:
        paths = [Path(p.strip()) for p in str(parquet_paths).split(",") if p.strip()]
        df = pd.concat([pd.read_parquet(p) for p in paths], ignore_index=True)
        keep = (df["quality_label"] >= 0.0) | (df["ectopy_label"] >= 0.0)
        df = df.loc[keep].reset_index(drop=True)

        self.sample_rate = int(sample_rate)
        self.window_samples = int(round(window_seconds * sample_rate))
        self.augment = bool(augment)
        self._base_seed = int(seed)
        self.shift_modes = df["speed_shift_mode"].astype(str).tolist()
        self.quality = df["quality_label"].to_numpy(dtype=np.float32)
        self.ectopy = df["ectopy_label"].to_numpy(dtype=np.float32)
        self.waveforms = [
            normalize_waveform(np.asarray(s, dtype=np.float32)) for s in df["samples"]
        ]

    def __len__(self) -> int:
        return len(self.waveforms)

    def __getitem__(self, index: int) -> tuple[np.ndarray, int, float, float]:
        rng = np.random.default_rng(
            self._base_seed + index * 7919 + np.random.randint(0, 1_000_000)
        )
        wav = apply_domain_speed_shift(
            self.waveforms[index], self.shift_modes[index], rng, sample_rate=self.sample_rate
        )
        if wav.size > self.window_samples:
            st = int(rng.integers(0, wav.size - self.window_samples + 1))
            wav = wav[st : st + self.window_samples]
        if self.augment and float(self.quality[index]) != 0.0:
            wav = augment_waveform(wav, rng, sample_rate=self.sample_rate)
        return wav, int(wav.size), float(self.quality[index]), float(self.ectopy[index])


def collate_aux_cotrain(
    items: list[tuple[np.ndarray, int, float, float]],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Collate variable-length auxiliary quality/ectopy waveforms."""
    bsz = len(items)
    lens = np.array([max(1, it[1]) for it in items], dtype=np.int64)
    max_len = int(lens.max())
    padded = np.zeros((bsz, max_len), dtype=np.float32)
    quals = np.full(bsz, -1.0, dtype=np.float32)
    ectos = np.full(bsz, -1.0, dtype=np.float32)
    for i, (wav, _, q, e) in enumerate(items):
        padded[i, : wav.size] = wav
        quals[i] = q
        ectos[i] = e
    return (
        torch.from_numpy(padded),
        torch.from_numpy(lens),
        torch.from_numpy(quals),
        torch.from_numpy(ectos),
    )
