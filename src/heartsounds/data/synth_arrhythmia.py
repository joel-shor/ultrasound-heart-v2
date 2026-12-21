"""P6: Physics-accurate synthetic fetal arrhythmia augmentation on home-phone Normal clips.

Synthesizes brief (1.5-6 s) Premature Atrial Contractions (`PAC`), 2:1 / Wenckebach
Atrioventricular Block (`AVB`), and Supraventricular Tachycardia (`TOO_FAST`) episodes
inside genuine home-phone `NORMAL` Doppler recordings (`normals-20241116/`) from the
current training fold (`trn_sub` ONLY — zero validation or test leakage).

Crucial acoustic invariant:
Instead of naive linear time-stretching (which shifts Doppler carrier pitch and microphone
noise spectrum, creating an artificial spectral tell), beat intervals are shortened via
smooth raised-cosine cross-faded diastolic truncation and lengthened via Hann overlap-add
extension of the local low-energy diastasis trough — preserving exact 4 kHz phone noise PSD
and valve/flow Doppler frequencies.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.signal

from heartsounds.data.augment import normalize_waveform
from heartsounds.dsp.periodicity import extract_beat_intervals

DEFAULT_TEMPLATES: dict[str, list[list[float]]] = {
    "PREMATURE_ATRIAL_CONTRACTION": [
        [1.0, 0.62, 1.36, 1.0, 0.99, 0.65, 1.33],
        [1.0, 0.58, 1.40, 1.01, 1.0, 1.0],
        [1.0, 0.66, 1.30, 0.67, 1.31, 0.65, 1.34],
        [1.0, 0.56, 1.82, 1.02, 1.0],
    ],
    "ATRIOVENTRICULAR_BLOCK": [
        [1.0, 1.98, 2.02, 1.96, 2.04, 1.99],
        [1.0, 1.14, 1.26, 1.94, 1.02, 1.15, 1.96],
        [1.0, 2.12, 2.08, 2.15, 2.10],
    ],
    "TOO_FAST": [
        [0.58, 0.57, 0.58, 0.56, 0.57, 0.58, 0.57, 0.58, 0.57],
        [0.63, 0.62, 0.64, 0.62, 0.63, 0.63, 0.62, 0.64],
        [1.0, 0.94, 0.60, 0.59, 0.58, 0.59, 0.58, 0.59, 0.60],
    ],
}


def load_arrhythmia_templates(path: str | Path | None) -> dict[str, list[list[float]]]:
    """Load NIFEA DB + clinical fetal arrhythmia R-R ratio sequences."""
    if path is not None and Path(path).is_file():
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        out: dict[str, list[list[float]]] = {}
        for key in ("PREMATURE_ATRIAL_CONTRACTION", "ATRIOVENTRICULAR_BLOCK", "TOO_FAST"):
            seqs = [list(map(float, s)) for s in raw.get(key, []) if len(s) >= 4]
            out[key] = seqs or DEFAULT_TEMPLATES[key]
        return out
    return DEFAULT_TEMPLATES


def _fast_shannon_envelope_400hz(wav_4k: np.ndarray, sample_rate: int = 4000) -> np.ndarray:
    """Extract 400 Hz smoothed Shannon energy envelope in `[65, 550] Hz` Doppler heartbeat band."""
    sos = scipy.signal.butter(
        3, [65.0 / (0.5 * sample_rate), 550.0 / (0.5 * sample_rate)], btype="bandpass", output="sos"
    )
    bp = scipy.signal.sosfiltfilt(sos, wav_4k.astype(np.float64))
    scale = float(np.percentile(np.abs(bp), 98)) + 1e-7
    norm_sq = np.clip((bp / scale) ** 2, 1e-8, 1.0)
    shannon = -norm_sq * np.log(norm_sq)
    # Decimate 4000 -> 400 Hz via 50 ms boxcar smoothing + stride 10
    kernel = np.ones(200, dtype=np.float64) / 200.0
    smooth = np.convolve(shannon, kernel, mode="same")
    return smooth[::10].astype(np.float32)


def _crossfade_concat(a: np.ndarray, b: np.ndarray, xfade: int = 100) -> np.ndarray:
    """Concatenate `a` and `b` with a `xfade`-sample (`25 ms` @ 4 kHz) raised-cosine cross-fade."""
    if a.size == 0:
        return b
    if b.size == 0:
        return a
    k = min(xfade, a.size // 3, b.size // 3)
    if k < 4:
        return np.concatenate([a, b])
    t = np.linspace(0.0, np.pi, k, dtype=np.float32)
    w_out = 0.5 * (1.0 + np.cos(t))
    w_in = 1.0 - w_out
    blended = a[-k:] * w_out + b[:k] * w_in
    return np.concatenate([a[:-k], blended, b[k:]])


def _modify_single_cycle_duration(
    cycle: np.ndarray,
    ratio: float,
    rng: np.random.Generator,
    *,
    sample_rate: int = 4000,
) -> np.ndarray:
    """Adjust one beat-to-beat cycle `[peak_i, peak_{i+1}]` by `ratio` without pitch distortion."""
    n = cycle.size
    target_n = max(int(0.18 * sample_rate), int(round(n * float(np.clip(ratio, 0.45, 2.50)))))
    if abs(target_n - n) <= int(0.015 * sample_rate):
        return cycle

    xfade = int(0.022 * sample_rate)  # 22 ms smooth cross-fade
    if target_n < n:
        # Premature beat / SVT: preserve systolic peak + early diastole, truncate late diastasis
        # Keep the final 25 ms leading into the next peak so phase continuity into beat_{i+1} holds
        tail_keep = min(int(0.035 * sample_rate), target_n // 3)
        head_keep = max(xfade + 4, target_n - tail_keep + xfade)
        head = cycle[: min(n, head_keep)]
        tail = cycle[max(0, n - tail_keep - xfade) :]
        joined = _crossfade_concat(head, tail, xfade=xfade)
        return joined[:target_n]

    # Pause / AV block: find the lowest-energy trough window in the second half of the cycle
    # and extend ambient phone background via Hann-crossfaded trough tiles
    extra = target_n - n
    trough_len = min(max(int(0.09 * sample_rate), n // 4), n // 2)
    half_start = n // 3
    best_st = half_start
    best_e = float("inf")
    step = max(8, trough_len // 4)
    for st in range(half_start, max(half_start + 1, n - trough_len - step), step):
        seg_e = float(np.mean(cycle[st : st + trough_len] ** 2))
        if seg_e < best_e:
            best_e = seg_e
            best_st = st

    split_pt = best_st + trough_len // 2
    trough_tile = cycle[best_st : best_st + trough_len].copy()
    prefix = cycle[:split_pt]
    suffix = cycle[split_pt:]

    cur = prefix
    added = 0
    while added < extra:
        need = extra - added
        # Mild random polarity/offset jitter on trough ambient noise prevents comb periodicity
        chunk = trough_tile.copy()
        if rng.random() < 0.5:
            chunk = chunk[::-1].copy()
        take = min(chunk.size, need + xfade)
        prev_len = cur.size
        cur = _crossfade_concat(cur, chunk[:take], xfade=min(xfade, take // 2))
        added += max(1, cur.size - prev_len)
        if trough_tile.size < 16:
            break

    full = _crossfade_concat(cur, suffix, xfade=xfade)
    return full


def synthesize_arrhythmia_on_waveform(
    wav_4k: np.ndarray,
    templates_for_subtype: list[list[float]],
    rng: np.random.Generator,
    *,
    sample_rate: int = 4000,
) -> np.ndarray | None:
    """Splice a realistic fetal arrhythmia episode into a clean Normal 4 kHz Doppler clip.

    Returns `None` if the clip does not have a sufficiently clean, periodic baseline beat train.
    """
    if wav_4k.size < int(10.0 * sample_rate):
        return None

    env_400 = _fast_shannon_envelope_400hz(wav_4k, sample_rate=sample_rate)
    beat_times_s, _ = extract_beat_intervals(env_400, env_sr=400, min_beat_distance_s=0.28)
    if beat_times_s.size < 14:
        return None

    ibis = np.diff(beat_times_s)
    # Find a clean contiguous run of >= 10 steady fetal beats (0.31s..0.60s -> 100..193 BPM)
    good_ibi = (ibis >= 0.31) & (ibis <= 0.60)
    tmpl = templates_for_subtype[int(rng.integers(0, len(templates_for_subtype)))]
    k_beats = len(tmpl)

    candidate_starts: list[int] = []
    for i in range(1, len(ibis) - k_beats - 1):
        sub = ibis[i : i + k_beats]
        if bool(np.all(good_ibi[i : i + k_beats])):
            cv = float(np.std(sub) / (np.median(sub) + 1e-6))
            if cv < 0.18:
                candidate_starts.append(i)

    if not candidate_starts:
        return None

    st_idx = candidate_starts[int(rng.integers(0, len(candidate_starts)))]
    peak_samples = np.clip(
        np.round(beat_times_s * sample_rate).astype(np.int64), 0, wav_4k.size - 1
    )

    p_first = int(peak_samples[st_idx])
    p_last = int(peak_samples[st_idx + k_beats])
    out = wav_4k[:p_first].copy()

    xfade = int(0.018 * sample_rate)
    for j in range(k_beats):
        c0 = int(peak_samples[st_idx + j])
        c1 = int(peak_samples[st_idx + j + 1])
        raw_cyc = wav_4k[c0:c1]
        jittered_ratio = float(tmpl[j]) * float(rng.uniform(0.96, 1.04))
        warped_cyc = _modify_single_cycle_duration(
            raw_cyc, jittered_ratio, rng, sample_rate=sample_rate
        )
        out = _crossfade_concat(out, warped_cyc, xfade=xfade)

    out = _crossfade_concat(out, wav_4k[p_last:], xfade=xfade)
    return normalize_waveform(out)


def build_fold_synthetic_home_abnormals(
    train_df: pd.DataFrame,
    *,
    synth_fraction: float,
    templates_path: str | Path | None,
    sample_rate: int = 4000,
    seed: int = 42,
) -> pd.DataFrame:
    """Generate fold-isolated synthetic home-phone arrhythmia rows from `train_df` ONLY.

    `synth_fraction` controls the ratio of synthetic home-phone positives added relative to
    existing positive clips in `train_df` (e.g. `0.50` adds ~138 synthetic home-phone positives
    alongside ~276 real fold positives, tripling home-phone positive coverage!).
    """
    if synth_fraction <= 0.0:
        return train_df

    rng = np.random.default_rng(seed)
    templates = load_arrhythmia_templates(templates_path)

    # Strictly select NORMAL clips originating from home-phone folder (`normals-20241116` / `normal/`)
    uris = train_df["primary_raw_gcs_uri"].astype(str)
    is_home_norm = (train_df["curated_label"] == 0) & (
        uris.str.contains("normal/", case=False, na=False)
    )
    pool_df = train_df.loc[is_home_norm].reset_index(drop=True)
    if len(pool_df) == 0:
        pool_df = train_df.loc[train_df["curated_label"] == 0].reset_index(drop=True)

    n_real_pos = max(10, int((train_df["curated_label"] == 1).sum()))
    n_target_synth = max(1, int(round(n_real_pos * float(synth_fraction))))

    perm = rng.permutation(len(pool_df))
    subtype_choices = (
        "PREMATURE_ATRIAL_CONTRACTION",
        "PREMATURE_ATRIAL_CONTRACTION",
        "ATRIOVENTRICULAR_BLOCK",
        "TOO_FAST",
    )

    synth_rows: list[dict[str, object]] = []
    for idx in perm:
        if len(synth_rows) >= n_target_synth:
            break
        row = pool_df.iloc[int(idx)]
        wav = np.asarray(row["samples"], dtype=np.float32)
        # Center/random crop ultra-long clips to 26s before synthesis so arrhythmias land inside 20s crops!
        max_len = int(26.0 * sample_rate)
        if wav.size > max_len:
            st = int(rng.integers(0, wav.size - max_len + 1))
            wav = wav[st : st + max_len]

        chosen_sub = subtype_choices[len(synth_rows) % len(subtype_choices)]
        synth_wav = synthesize_arrhythmia_on_waveform(
            wav, templates[chosen_sub], rng, sample_rate=sample_rate
        )
        if synth_wav is None:
            continue

        new_row = row.to_dict()
        new_row["recording_id"] = f"{row['recording_id']}__synth_{chosen_sub[:3].lower()}_{len(synth_rows)}"
        new_row["curated_label"] = 1
        new_row["curated_subtype"] = chosen_sub
        new_row["duration_s"] = round(float(synth_wav.size / sample_rate), 3)
        new_row["samples"] = synth_wav
        synth_rows.append(new_row)

    if not synth_rows:
        return train_df

    synth_df = pd.DataFrame(synth_rows)[list(train_df.columns)]
    print(
        f"[P6-synth] Generated {len(synth_df)}/{n_target_synth} physics-warped home-phone "
        f"arrhythmia recordings inside training fold (0 val/test overlap)",
        flush=True,
    )
    return pd.concat([train_df, synth_df], ignore_index=True)
