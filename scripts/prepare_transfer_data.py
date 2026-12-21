#!/usr/bin/env python3
"""Download, standardize (4,000 Hz Parquet), and stage P1-P6 auxiliary data & checkpoints.

Stages temporary downloads/extractions on fast NVMe (`/scratch/hs2_transfer_build`)
and copies immutable standardized artifacts to `/workspace/hs2_transfer/` so all
Cedar AWS H200 batch jobs share fast, deterministic inputs without external network flakiness.
"""

from __future__ import annotations

import argparse
import io
import json
import os
import shutil
import subprocess
import sys
import urllib.request
import zipfile
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import py7zr
import scipy.io
import scipy.signal
import soundfile as sf
import wfdb
from huggingface_hub import HfApi, hf_hub_download, snapshot_download

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from heartsounds.data.external_datasets import (  # noqa: E402
    resample_to_target_sr,
    slice_waveform_windows,
    validate_external_waveform_df,
)

TARGET_SR = 4000


def _download_file(url: str, dst: Path, *, use_curl: bool = False) -> Path:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.is_file() and dst.stat().st_size > 0:
        return dst
    tmp = dst.with_suffix(dst.suffix + ".part")
    if (use_curl or "zenodo.org" in url) and shutil.which("curl"):
        subprocess.run(
            ["curl", "-fSL", "--retry", "4", "--retry-delay", "3", "-o", str(tmp), url],
            check=True,
        )
    else:
        req = urllib.request.Request(url)
        with urllib.request.urlopen(req, timeout=60) as resp, open(tmp, "wb") as fout:
            shutil.copyfileobj(resp, fout, length=1024 * 1024)
    tmp.replace(dst)
    return dst


def _safe_copy_to_workspace(src: Path, dst: Path) -> None:
    """Copy a finished artifact onto S3-backed `/workspace` without in-place overwrite."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.is_file() and dst.stat().st_size == src.stat().st_size:
        return
    if dst.is_file():
        dst.unlink()
    shutil.copyfile(src, dst)


def _zenodo_file_map(record_id: str) -> dict[str, str]:
    known: dict[str, dict[str, str]] = {
        "16877955": {
            "Repository_Master_Final.xlsx": "https://zenodo.org/records/16877955/files/Repository_Master_Final.xlsx?download=1",
            "Full_Doppler_Measurements_Final.7z": "https://zenodo.org/records/16877955/files/Full_Doppler_Measurements_Final.7z?download=1",
        },
        "1487995": {
            "cliffordlab/fhr_dus1-v1.0.5.zip": "https://zenodo.org/api/records/1487995/files/cliffordlab/fhr_dus1-v1.0.5.zip/content",
        },
        "13983110": {
            "papagei_s.pt": "https://zenodo.org/records/13983110/files/papagei_s.pt?download=1",
            "papagei_p.pt": "https://zenodo.org/records/13983110/files/papagei_p.pt?download=1",
        },
    }
    if record_id in known:
        return known[record_id]
    with urllib.request.urlopen(f"https://zenodo.org/api/records/{record_id}", timeout=30) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    return {f["key"]: f["links"]["self"] for f in data.get("files", [])}


def _read_any_audio_4k(path: Path) -> np.ndarray:
    ext = path.suffix.lower()
    if ext in (".wav", ".flac", ".ogg"):
        data, sr = sf.read(str(path), dtype="float32", always_2d=False)
        return resample_to_target_sr(np.asarray(data, dtype=np.float32), int(sr), TARGET_SR)
    if ext == ".mat":
        mat = scipy.io.loadmat(str(path))
        best: np.ndarray | None = None
        for k, v in mat.items():
            if k.startswith("__") or not isinstance(v, np.ndarray) or not np.issubdtype(v.dtype, np.number):
                continue
            flat = np.asarray(v, dtype=np.float32).reshape(-1)
            if flat.size >= 4000 and (best is None or flat.size > best.size):
                best = flat
        if best is not None:
            # Default 4000 Hz or infer from length (fhr_dus1 uses 4000 Hz or 44100 Hz)
            est_sr = 44100 if best.size > 400_000 else 4000
            return resample_to_target_sr(best, est_sr, TARGET_SR)
    return np.zeros(0, dtype=np.float32)


def _process_vge_worker(args: tuple[str, str, int]) -> list[dict[str, Any]]:
    fpath_str, site_tag, max_win = args
    fpath = Path(fpath_str)
    try:
        wav4k = _read_any_audio_4k(fpath)
    except Exception:
        return []
    wins = slice_waveform_windows(
        wav4k,
        sample_rate=TARGET_SR,
        min_seconds=4.0,
        max_window_seconds=20.0,
        max_windows_per_file=max_win,
    )
    is_prec = site_tag == "precordial"
    rows: list[dict[str, Any]] = []
    stem = fpath.stem.replace(" ", "_")
    for idx, seg in enumerate(wins):
        rows.append(
            {
                "recording_id": f"vge_{site_tag[:4]}_{stem}_w{idx}",
                "source_dataset": "vge_precordial" if is_prec else "vge_subclavian",
                "modality": "cw_doppler_cardiac" if is_prec else "cw_doppler_vascular",
                "speed_shift_mode": "adult_to_fetal",
                "quality_label": -1.0,
                "ectopy_label": -1.0,
                "duration_s": round(float(seg.size / TARGET_SR), 3),
                "samples": seg,
            }
        )
    return rows


def stage_curated_and_v1_baselines(scratch_dir: Path, ws_dir: Path) -> None:
    print("[stage] Syncing curated 4 kHz dataset & GCS v1 baselines...", flush=True)
    local_curated = Path("/scratch/v2_curated")
    ws_curated = ws_dir / "datasets" / "v2_curated"
    ws_curated.mkdir(parents=True, exist_ok=True)
    if local_curated.is_dir():
        for f in sorted(local_curated.iterdir()):
            if f.is_file():
                _safe_copy_to_workspace(f, ws_curated / f.name)
    else:
        from google.cloud import storage

        client = storage.Client(project="heartsounds")
        for blob in client.list_blobs("data-processed-dualregion", prefix="v2_curated/"):
            rel = blob.name[len("v2_curated/") :]
            if "/" in rel or not rel:
                continue
            tmp_f = scratch_dir / "v2_curated" / rel
            tmp_f.parent.mkdir(parents=True, exist_ok=True)
            if not tmp_f.is_file():
                blob.download_to_filename(str(tmp_f))
            _safe_copy_to_workspace(tmp_f, ws_curated / rel)

    # Pull v1 baseline predictions from GCS
    from google.cloud import storage

    v1_tmp = scratch_dir / "v1_baselines"
    v1_tmp.mkdir(parents=True, exist_ok=True)
    v1_ws = ws_dir / "v1_baselines"
    v1_ws.mkdir(parents=True, exist_ok=True)
    client = storage.Client(project="heartsounds")
    for blob in client.list_blobs("data-processed-dualregion", prefix="v2_curated/predictions_v1/"):
        fname = Path(blob.name).name
        if not fname:
            continue
        lf = v1_tmp / fname
        if not lf.is_file():
            blob.download_to_filename(str(lf))
        _safe_copy_to_workspace(lf, v1_ws / fname)
    print(f"[stage] Synced curated data -> {ws_curated} and v1 baselines -> {v1_ws}", flush=True)


def prepare_p1_vge_doppler(scratch_dir: Path, ws_dir: Path) -> Path:
    out_pq = scratch_dir / "datasets" / "p1_vge_doppler.parquet"
    ws_pq = ws_dir / "datasets" / "p1_vge_doppler.parquet"
    if ws_pq.is_file() and ws_pq.stat().st_size > 10_000_000:
        print(f"[P1] Already staged at {ws_pq}", flush=True)
        return ws_pq

    raw_dir = scratch_dir / "raw" / "p1_vge"
    raw_dir.mkdir(parents=True, exist_ok=True)
    zmap = _zenodo_file_map("16877955")
    xlsx_key = next(k for k in zmap if k.endswith(".xlsx"))
    arch_key = next(k for k in zmap if k.endswith(".7z"))

    print(f"[P1] Downloading VGE metadata ({xlsx_key}) & 9.4 GB archive ({arch_key})...", flush=True)
    xlsx_path = _download_file(zmap[xlsx_key], raw_dir / xlsx_key)
    arch_path = _download_file(zmap[arch_key], raw_dir / arch_key, use_curl=True)

    ext_dir = raw_dir / "extracted"
    marker = raw_dir / ".extracted_ok"
    if not marker.is_file():
        if ext_dir.exists():
            shutil.rmtree(ext_dir)
        ext_dir.mkdir(parents=True, exist_ok=True)
        print("[P1] Extracting Full_Doppler_Measurements_Final.7z onto /scratch NVMe...", flush=True)
        with py7zr.SevenZipFile(arch_path, mode="r") as zf:
            zf.extractall(path=ext_dir)
        marker.write_text("ok\n", encoding="utf-8")

    # Build filename -> precordial/subclavian lookup from Excel + path heuristics
    site_by_stem: dict[str, str] = {}
    try:
        meta_df = pd.read_excel(xlsx_path)
        str_cols = [c for c in meta_df.columns if meta_df[c].dtype == object]
        for row in meta_df[str_cols].itertuples(index=False):
            joined = " ".join(str(x) for x in row if pd.notna(x))
            low = joined.lower()
            site = (
                "precordial"
                if ("precord" in low or " pc " in f" {low} " or "_pc_" in low)
                else ("subclavian" if ("subclav" in low or " sc " in f" {low} " or "_sc_" in low) else "")
            )
            if site:
                for val in row:
                    if isinstance(val, str) and len(val) >= 3:
                        st = Path(val.strip()).stem.lower()
                        site_by_stem[st] = site
    except Exception as exc:
        print(f"[P1] Note: Excel parse fallback ({exc}); using path/filename tags", flush=True)

    audio_files = [
        p
        for p in sorted(ext_dir.rglob("*"))
        if p.is_file() and p.suffix.lower() in (".wav", ".flac", ".ogg")
    ]
    print(f"[P1] Discovered {len(audio_files)} VGE CW Doppler audio files. Resampling to 4 kHz...", flush=True)

    tasks: list[tuple[str, str, int]] = []
    for p in audio_files:
        p_low = str(p).lower()
        st = p.stem.lower()
        if st in site_by_stem:
            site = site_by_stem[st]
        elif "precord" in p_low or "_pc" in p_low or "/pc/" in p_low or "pc_" in st:
            site = "precordial"
        else:
            site = "subclavian"
        # Take up to 2 windows for precordial cardiac CW Doppler, 1 window for subclavian
        tasks.append((str(p), site, 2 if site == "precordial" else 1))

    all_rows: list[dict[str, Any]] = []
    with ProcessPoolExecutor(max_workers=min(16, os.cpu_count() or 8)) as pool:
        for batch in pool.map(_process_vge_worker, tasks, chunksize=64):
            all_rows.extend(batch)

    # Deduplicate recording_ids deterministically
    seen_ids: set[str] = set()
    dedup_rows: list[dict[str, Any]] = []
    for r in all_rows:
        rid = r["recording_id"]
        if rid in seen_ids:
            rid = f"{rid}_{len(dedup_rows)}"
            r["recording_id"] = rid
        seen_ids.add(rid)
        dedup_rows.append(r)

    df = validate_external_waveform_df(pd.DataFrame(dedup_rows))
    out_pq.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out_pq, index=False, compression="zstd")
    _safe_copy_to_workspace(out_pq, ws_pq)
    hrs = float(df["duration_s"].sum() / 3600.0)
    print(
        f"[P1] Saved {len(df)} 4 kHz CW Doppler segments ({hrs:.2f} hours) -> {ws_pq}",
        flush=True,
    )
    return ws_pq


def prepare_p2_fetal_doppler(scratch_dir: Path, ws_dir: Path) -> Path:
    out_pq = scratch_dir / "datasets" / "p2_fetal_doppler.parquet"
    ws_pq = ws_dir / "datasets" / "p2_fetal_doppler.parquet"
    if ws_pq.is_file() and ws_pq.stat().st_size > 50_000:
        print(f"[P2] Already staged at {ws_pq}", flush=True)
        return ws_pq

    raw_dir = scratch_dir / "raw" / "p2_fetal_doppler"
    raw_dir.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []

    # 1. Clifford Lab fhr_dus1 (Zenodo 1487995) — 3.3 MHz handheld 1D fetal Doppler
    zmap = _zenodo_file_map("1487995")
    zip_key = next(iter(zmap.keys()))
    fhr_zip = _download_file(zmap[zip_key], raw_dir / "fhr_dus1.zip")
    fhr_ext = raw_dir / "fhr_dus1"
    if not fhr_ext.exists():
        with zipfile.ZipFile(fhr_zip) as zf:
            zf.extractall(fhr_ext)

    for p in sorted(fhr_ext.rglob("*")):
        if p.is_file() and p.suffix.lower() in (".wav", ".flac", ".mat"):
            wav4k = _read_any_audio_4k(p)
            for idx, seg in enumerate(
                slice_waveform_windows(wav4k, min_seconds=3.0, max_window_seconds=20.0, max_windows_per_file=12)
            ):
                rows.append(
                    {
                        "recording_id": f"fhr_dus1_{p.stem}_{idx}",
                        "source_dataset": "fhr_dus1",
                        "modality": "fetal_doppler",
                        "speed_shift_mode": "none",
                        "quality_label": 0.90,
                        "ectopy_label": 0.0,
                        "duration_s": round(float(seg.size / TARGET_SR), 3),
                        "samples": seg,
                    }
                )

    # 2. PhysioNet NInFEA (ninfea/1.0.0) — inspect index for PWD/audio/wfdb files
    try:
        req = urllib.request.Request(
            "https://physionet.org/files/ninfea/1.0.0/RECORDS",
            headers={"User-Agent": "Mozilla/5.0"},
        )
        with urllib.request.urlopen(req, timeout=20) as resp:
            ninfea_recs = [ln.strip() for ln in resp.read().decode().splitlines() if ln.strip()]
        # Check pwd_envelopes or audio if listed, plus download pwd_envelopes directory listing
        pwd_req = urllib.request.Request(
            "https://physionet.org/files/ninfea/1.0.0/",
            headers={"User-Agent": "Mozilla/5.0"},
        )
        with urllib.request.urlopen(pwd_req, timeout=20) as resp:
            root_html = resp.read().decode("utf-8", errors="replace")
        import re

        subdirs = [d for d in re.findall(r'href="([^"/]+/)"', root_html) if d != "../"]
        for sd in subdirs:
            if "doppler" in sd.lower() or "pwd" in sd.lower() or "audio" in sd.lower() or "bin" in sd.lower():
                s_req = urllib.request.Request(
                    f"https://physionet.org/files/ninfea/1.0.0/{sd}",
                    headers={"User-Agent": "Mozilla/5.0"},
                )
                with urllib.request.urlopen(s_req, timeout=20) as s_resp:
                    s_html = s_resp.read().decode("utf-8", errors="replace")
                for fn in re.findall(r'href="([^"]+\.(?:wav|mat|csv|txt))"', s_html)[:60]:
                    dst = _download_file(
                        f"https://physionet.org/files/ninfea/1.0.0/{sd}{fn}",
                        raw_dir / "ninfea" / sd / fn,
                    )
                    if dst.suffix.lower() in (".wav", ".mat"):
                        w4 = _read_any_audio_4k(dst)
                        for idx, seg in enumerate(slice_waveform_windows(w4, min_seconds=3.0, max_window_seconds=20.0)):
                            rows.append(
                                {
                                    "recording_id": f"ninfea_{dst.stem}_{idx}",
                                    "source_dataset": "ninfea_doppler",
                                    "modality": "fetal_doppler",
                                    "speed_shift_mode": "none",
                                    "quality_label": 0.85,
                                    "ectopy_label": 0.0,
                                    "duration_s": round(float(seg.size / TARGET_SR), 3),
                                    "samples": seg,
                                }
                            )
        _ = ninfea_recs
    except Exception as exc:
        print(f"[P2] NInFEA optional scan note: {exc}", flush=True)

    # 3. Optional drop-in directory for 2026-27 1D-DUS challenge files
    dropin = ws_dir / "raw" / "1d_dus"
    if dropin.is_dir():
        for p in sorted(dropin.rglob("*")):
            if p.is_file() and p.suffix.lower() in (".wav", ".flac", ".ogg"):
                w4 = _read_any_audio_4k(p)
                for idx, seg in enumerate(slice_waveform_windows(w4, min_seconds=3.0, max_window_seconds=20.0)):
                    rows.append(
                        {
                            "recording_id": f"dus26_{p.stem}_{idx}",
                            "source_dataset": "physionet_1d_dus_2026",
                            "modality": "fetal_doppler",
                            "speed_shift_mode": "none",
                            "quality_label": -1.0,
                            "ectopy_label": -1.0,
                            "duration_s": round(float(seg.size / TARGET_SR), 3),
                            "samples": seg,
                        }
                    )

    seen: set[str] = set()
    clean_rows = []
    for r in rows:
        rid = r["recording_id"]
        if rid in seen:
            rid = f"{rid}_{len(clean_rows)}"
            r["recording_id"] = rid
        seen.add(rid)
        clean_rows.append(r)

    df = validate_external_waveform_df(pd.DataFrame(clean_rows))
    out_pq.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out_pq, index=False, compression="zstd")
    _safe_copy_to_workspace(out_pq, ws_pq)
    print(
        f"[P2] Saved {len(df)} open fetal Doppler segments ({df['duration_s'].sum()/60.0:.1f} min) -> {ws_pq}",
        flush=True,
    )
    return ws_pq


def prepare_p3_pooled_pcg_and_p2_quality(scratch_dir: Path, ws_dir: Path) -> tuple[Path, Path]:
    out_pcg = scratch_dir / "datasets" / "p3_pooled_pcg.parquet"
    ws_pcg = ws_dir / "datasets" / "p3_pooled_pcg.parquet"
    out_qual = scratch_dir / "datasets" / "p2_quality_cotrain.parquet"
    ws_qual = ws_dir / "datasets" / "p2_quality_cotrain.parquet"
    if ws_pcg.is_file() and ws_qual.is_file() and ws_pcg.stat().st_size > 10_000_000:
        print(f"[P3/P2-qual] Already staged at {ws_pcg} and {ws_qual}", flush=True)
        return ws_pcg, ws_qual

    raw_dir = scratch_dir / "raw" / "p3_pcg"
    raw_dir.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []

    # --- 1. CirCor DigiScope (PhysioNet 2022, 4,000 Hz pediatric PCG) ---
    print("[P3] Downloading CirCor DigiScope 4 kHz pediatric PCG...", flush=True)
    circor_dir = raw_dir / "circor"
    circor_csv = _download_file(
        "https://physionet.org/files/circor-heart-sound/1.0.3/training_data.csv",
        circor_dir / "training_data.csv",
    )
    circor_recs_txt = _download_file(
        "https://physionet.org/files/circor-heart-sound/1.0.3/RECORDS",
        circor_dir / "RECORDS",
    )
    c_meta = pd.read_csv(circor_csv)
    age_by_pid = {str(r["Patient ID"]): str(r.get("Age", "")) for _, r in c_meta.iterrows()}
    murmur_by_pid = {str(r["Patient ID"]): str(r.get("Murmur", "")) for _, r in c_meta.iterrows()}
    c_recs = [ln.strip() for ln in circor_recs_txt.read_text().splitlines() if ln.strip()]

    def _dl_circor(rec: str) -> Path | None:
        url = f"https://physionet.org/files/circor-heart-sound/1.0.3/{rec}.wav"
        dst = circor_dir / f"{rec}.wav"
        try:
            return _download_file(url, dst)
        except Exception:
            return None

    with ThreadPoolExecutor(max_workers=16) as ex:
        c_wavs = [p for p in ex.map(_dl_circor, c_recs) if p is not None]

    for wp in c_wavs:
        pid = wp.stem.split("_")[0]
        age_str = age_by_pid.get(pid, "")
        mur_str = murmur_by_pid.get(pid, "")
        shift = "none" if age_str in ("Neonate", "Infant") else "mild_shift"
        qual = 0.15 if mur_str == "Unknown" else 0.92
        try:
            w4 = _read_any_audio_4k(wp)
        except Exception:
            continue
        for idx, seg in enumerate(slice_waveform_windows(w4, min_seconds=3.5, max_window_seconds=20.0, max_windows_per_file=2)):
            rows.append(
                {
                    "recording_id": f"circor_{wp.stem}_w{idx}",
                    "source_dataset": "circor_pcg",
                    "modality": "pediatric_pcg",
                    "speed_shift_mode": shift,
                    "quality_label": qual,
                    "ectopy_label": -1.0,
                    "duration_s": round(float(seg.size / TARGET_SR), 3),
                    "samples": seg,
                }
            )
    print(f"[P3] Added CirCor segments (cumulative={len(rows)})", flush=True)

    # --- 2. PhysioNet / CinC 2016 (3,153 multi-device PCGs + noisy/unsure quality) ---
    print("[P3] Downloading PhysioNet/CinC 2016 training.zip + annotations.zip...", flush=True)
    cinc_dir = raw_dir / "cinc16"
    cinc_zip = _download_file(
        "https://physionet.org/files/challenge-2016/1.0.0/training.zip",
        cinc_dir / "training.zip",
        use_curl=True,
    )
    ann_zip = _download_file(
        "https://physionet.org/files/challenge-2016/1.0.0/annotations.zip",
        cinc_dir / "annotations.zip",
    )
    cinc_ext = cinc_dir / "extracted"
    if not cinc_ext.exists():
        with zipfile.ZipFile(cinc_zip) as zf:
            zf.extractall(cinc_ext)
        with zipfile.ZipFile(ann_zip) as zf:
            zf.extractall(cinc_ext / "annotations")

    noisy_ids: set[str] = set()
    for ref_csv in cinc_ext.rglob("REFERENCE-SQI.csv"):
        for ln in ref_csv.read_text(errors="replace").splitlines():
            parts = [x.strip() for x in ln.split(",")]
            if len(parts) >= 3 and parts[2] == "0":
                noisy_ids.add(parts[0])
    for ref_noisy in cinc_ext.rglob("REFERENCE_withSQI.csv"):
        for ln in ref_noisy.read_text(errors="replace").splitlines():
            parts = [x.strip() for x in ln.split(",")]
            if len(parts) >= 3 and parts[2] == "0":
                noisy_ids.add(parts[0])

    for wp in sorted(cinc_ext.rglob("*.wav")):
        qual = 0.10 if wp.stem in noisy_ids else 0.90
        try:
            w4 = _read_any_audio_4k(wp)
        except Exception:
            continue
        for idx, seg in enumerate(slice_waveform_windows(w4, min_seconds=3.5, max_window_seconds=20.0, max_windows_per_file=2)):
            rows.append(
                {
                    "recording_id": f"cinc16_{wp.stem}_w{idx}",
                    "source_dataset": "cinc16_pcg",
                    "modality": "adult_pcg",
                    "speed_shift_mode": "adult_to_fetal",
                    "quality_label": qual,
                    "ectopy_label": -1.0,
                    "duration_s": round(float(seg.size / TARGET_SR), 3),
                    "samples": seg,
                }
            )
    print(f"[P3] Added CinC16 segments (cumulative={len(rows)})", flush=True)

    # --- 3. SUFHSDB (Shiraz Univ. Fetal + Maternal Heart Sounds, 16 kHz -> 4 kHz) ---
    print("[P3] Downloading SUFHSDB fetal & maternal PCG...", flush=True)
    suf_dir = raw_dir / "sufhsdb"
    suf_recs = [
        ln.strip()
        for ln in _download_file(
            "https://physionet.org/files/sufhsdb/1.0.1/RECORDS", suf_dir / "RECORDS"
        )
        .read_text()
        .splitlines()
        if ln.strip()
    ]

    def _dl_suf(rec: str) -> Path | None:
        try:
            return _download_file(
                f"https://physionet.org/files/sufhsdb/1.0.1/{rec}.wav", suf_dir / f"{rec}.wav"
            )
        except Exception:
            return None

    with ThreadPoolExecutor(max_workers=16) as ex:
        suf_wavs = [p for p in ex.map(_dl_suf, suf_recs) if p is not None]
    for wp in suf_wavs:
        is_maternal = wp.stem.lower().startswith("m")
        try:
            w4 = _read_any_audio_4k(wp)
        except Exception:
            continue
        for idx, seg in enumerate(slice_waveform_windows(w4, min_seconds=3.5, max_window_seconds=20.0, max_windows_per_file=5)):
            rows.append(
                {
                    "recording_id": f"sufhsdb_{wp.stem}_w{idx}",
                    "source_dataset": "sufhsdb_fpcg",
                    "modality": "adult_pcg" if is_maternal else "fetal_pcg",
                    "speed_shift_mode": "adult_to_fetal" if is_maternal else "none",
                    "quality_label": 0.88,
                    "ectopy_label": 0.0,
                    "duration_s": round(float(seg.size / TARGET_SR), 3),
                    "samples": seg,
                }
            )
    print(f"[P3] Added SUFHSDB fetal PCG segments (cumulative={len(rows)})", flush=True)

    # --- 4. EPHNOGRAM (Simultaneous ECG+PCG under high-HR exercise & motion noise) ---
    print("[P3] Downloading EPHNOGRAM simultaneous exercise PCG...", flush=True)
    eph_dir = raw_dir / "ephnogram"
    eph_recs = [
        ln.strip()
        for ln in _download_file(
            "https://physionet.org/files/ephnogram/1.0.0/RECORDS", eph_dir / "RECORDS"
        )
        .read_text()
        .splitlines()
        if ln.strip()
    ]

    def _dl_eph(rec: str) -> Path | None:
        try:
            _download_file(
                f"https://physionet.org/files/ephnogram/1.0.0/{rec}.hea", eph_dir / f"{rec}.hea"
            )
            return _download_file(
                f"https://physionet.org/files/ephnogram/1.0.0/{rec}.dat", eph_dir / f"{rec}.dat"
            )
        except Exception:
            return None

    with ThreadPoolExecutor(max_workers=12) as ex:
        eph_dats = [p for p in ex.map(_dl_eph, eph_recs) if p is not None]

    for dp in eph_dats:
        rec_base = str(dp.with_suffix(""))
        try:
            record = wfdb.rdrecord(rec_base)
            sig_names = [s.upper() for s in record.sig_name]
            pcg_idx = next((i for i, s in enumerate(sig_names) if "PCG" in s), None)
            if pcg_idx is None:
                continue
            pcg_sig = record.p_signal[:, pcg_idx].astype(np.float32)
            w4 = resample_to_target_sr(pcg_sig, int(record.fs), TARGET_SR)
        except Exception:
            continue
        for idx, seg in enumerate(slice_waveform_windows(w4, min_seconds=4.0, max_window_seconds=20.0, max_windows_per_file=10)):
            rows.append(
                {
                    "recording_id": f"ephnogram_{dp.stem}_w{idx}",
                    "source_dataset": "ephnogram_pcg",
                    "modality": "adult_pcg",
                    "speed_shift_mode": "mild_shift",
                    "quality_label": -1.0,
                    "ectopy_label": 0.0,
                    "duration_s": round(float(seg.size / TARGET_SR), 3),
                    "samples": seg,
                }
            )
    print(f"[P3] Added EPHNOGRAM segments (cumulative={len(rows)})", flush=True)

    # --- 5. ZCHSound (Pediatric Clean vs Low-Quality CHD PCG) ---
    try:
        print("[P3] Downloading ZCHSound pediatric clean/noisy PCG...", flush=True)
        zch_zip = _download_file(
            "https://media.githubusercontent.com/media/WeiJieOvO/ZCHSound-Dataset/main/ZCHSound.zip",
            raw_dir / "zchsound" / "ZCHSound.zip",
            use_curl=True,
        )
        if zch_zip.stat().st_size > 100_000:
            zch_ext = raw_dir / "zchsound" / "extracted"
            if not zch_ext.exists():
                with zipfile.ZipFile(zch_zip) as zf:
                    zf.extractall(zch_ext)
            for wp in sorted(zch_ext.rglob("*.wav")):
                low_p = str(wp).lower()
                qual = 0.08 if ("low" in low_p or "nois" in low_p or "bad" in low_p) else 0.94
                try:
                    w4 = _read_any_audio_4k(wp)
                except Exception:
                    continue
                for idx, seg in enumerate(slice_waveform_windows(w4, min_seconds=3.0, max_window_seconds=20.0, max_windows_per_file=2)):
                    rows.append(
                        {
                            "recording_id": f"zch_{wp.parent.name}_{wp.stem}_w{idx}",
                            "source_dataset": "zchsound_pcg",
                            "modality": "pediatric_pcg",
                            "speed_shift_mode": "mild_shift",
                            "quality_label": qual,
                            "ectopy_label": -1.0,
                            "duration_s": round(float(seg.size / TARGET_SR), 3),
                            "samples": seg,
                        }
                    )
            print(f"[P3] Added ZCHSound segments (cumulative={len(rows)})", flush=True)
    except Exception as exc:
        print(f"[P3] ZCHSound LFS note: {exc}", flush=True)

    # --- 6. PASCAL / HeartbeatSounds (HF DynamicSuperb, extrasystole + artifact) ---
    try:
        print("[P3] Downloading PASCAL HeartbeatSounds (extrasystoles + artifacts)...", flush=True)
        api = HfApi()
        repo_id = "DynamicSuperb/HeartAnomalyDetection_HeartbeatSounds"
        files = [f for f in api.list_repo_files(repo_id, repo_type="dataset") if f.endswith(".parquet")]
        for pq_rel in files:
            local_pq = Path(hf_hub_download(repo_id=repo_id, filename=pq_rel, repo_type="dataset"))
            pdf = pd.read_parquet(local_pq)
            for r_idx, row in pdf.iterrows():
                aud = row.get("audio")
                lbl = str(row.get("label", row.get("answer", ""))).lower()
                raw_bytes = aud.get("bytes") if isinstance(aud, dict) else None
                if not raw_bytes:
                    continue
                try:
                    data, sr = sf.read(io.BytesIO(raw_bytes), dtype="float32", always_2d=False)
                    w4 = resample_to_target_sr(np.asarray(data, dtype=np.float32), int(sr), TARGET_SR)
                except Exception:
                    continue
                if w4.size < int(1.5 * TARGET_SR):
                    continue
                # Tile very short (<4s) PASCAL clips cleanly to 6s so temporal conv/tempogram stems work
                if w4.size < int(4.0 * TARGET_SR):
                    reps = int(np.ceil((6.0 * TARGET_SR) / w4.size))
                    w4 = np.tile(w4, reps)[: int(6.0 * TARGET_SR)]
                is_art = "artifact" in lbl
                is_ect = "extrasystole" in lbl or "extrahls" in lbl
                qual = 0.02 if is_art else 0.88
                ecto = 1.0 if is_ect else (0.0 if ("normal" in lbl or "murmur" in lbl or is_art) else -1.0)
                for idx, seg in enumerate(slice_waveform_windows(w4, min_seconds=3.0, max_window_seconds=20.0, max_windows_per_file=1)):
                    rows.append(
                        {
                            "recording_id": f"pascal_{Path(pq_rel).stem}_{r_idx}_w{idx}",
                            "source_dataset": "pascal_pcg",
                            "modality": "adult_pcg",
                            "speed_shift_mode": "adult_to_fetal" if not is_art else "none",
                            "quality_label": qual,
                            "ectopy_label": ecto,
                            "duration_s": round(float(seg.size / TARGET_SR), 3),
                            "samples": seg,
                        }
                    )
        print(f"[P3] Added PASCAL extrasystole/artifact segments (cumulative={len(rows)})", flush=True)
    except Exception as exc:
        print(f"[P3] PASCAL HF note: {exc}", flush=True)

    seen_ids: set[str] = set()
    dedup: list[dict[str, Any]] = []
    for r in rows:
        rid = r["recording_id"]
        if rid in seen_ids:
            rid = f"{rid}_{len(dedup)}"
            r["recording_id"] = rid
        seen_ids.add(rid)
        dedup.append(r)

    pcg_df = validate_external_waveform_df(pd.DataFrame(dedup))
    out_pcg.parent.mkdir(parents=True, exist_ok=True)
    pcg_df.to_parquet(out_pcg, index=False, compression="zstd")
    _safe_copy_to_workspace(out_pcg, ws_pcg)

    qual_df = pcg_df.loc[(pcg_df["quality_label"] >= 0.0) | (pcg_df["ectopy_label"] >= 0.0)].reset_index(drop=True)
    qual_df.to_parquet(out_qual, index=False, compression="zstd")
    _safe_copy_to_workspace(out_qual, ws_qual)

    hrs = float(pcg_df["duration_s"].sum() / 3600.0)
    print(
        f"[P3] Saved {len(pcg_df)} pooled cardiac PCG segments ({hrs:.2f} hours) -> {ws_pcg} "
        f"(and {len(qual_df)} quality/ectopy-labeled rows -> {ws_qual})",
        flush=True,
    )
    return ws_pcg, ws_qual


def prepare_p4_p5_checkpoints(scratch_dir: Path, ws_dir: Path) -> None:
    print("[P4/P5] Pre-caching open pretrained checkpoints...", flush=True)
    ckpt_tmp = scratch_dir / "pretrained_weights"
    ckpt_ws = ws_dir / "pretrained_weights"
    ckpt_tmp.mkdir(parents=True, exist_ok=True)
    ckpt_ws.mkdir(parents=True, exist_ok=True)

    # 1. CardioPHON 4 kHz BYOL-A2
    cphon = _download_file(
        "https://git.lih.lu/vdespotovic/cardiophon/-/raw/main/heart_sound_classification/checkpoints/pretrained_physionet_2022_4kHz.pth",
        ckpt_tmp / "cardiophon_4khz.pth",
    )
    _safe_copy_to_workspace(cphon, ckpt_ws / "cardiophon_4khz.pth")

    # 2. PaPaGei-S (5.7M 1D ResNet1DMoE)
    zmap_ppg = _zenodo_file_map("13983110")
    ppg_s = _download_file(zmap_ppg["papagei_s.pt"], ckpt_tmp / "papagei_s.pt")
    _safe_copy_to_workspace(ppg_s, ckpt_ws / "papagei_s.pt")

    # 3. M2D ViT-Base pure SSL (mr7, non-AS-FT!)
    m2d_pth_ws = ckpt_ws / "m2d_vit_base_mr7.pth"
    if not m2d_pth_ws.is_file():
        m2d_zip = _download_file(
            "https://github.com/nttcslab/m2d/releases/download/v0.3.0/m2d_vit_base-80x1001p16x16-221006-mr7_as_46ab246d.zip",
            ckpt_tmp / "m2d_mr7.zip",
            use_curl=True,
        )
        m2d_ext = ckpt_tmp / "m2d_ext"
        m2d_ext.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(m2d_zip) as zf:
            zf.extractall(m2d_ext)
        ckpt_cand = next(iter(sorted(m2d_ext.rglob("*.pth"))))
        _safe_copy_to_workspace(ckpt_cand, m2d_pth_ws)

    # 4. HF pure-SSL snapshots: EAT-Base-pretrain, Dasheng-Base, MERT-v1-95M
    for alias, repo in [
        ("eat_base_pretrain", "worstchan/EAT-base_epoch30_pretrain"),
        ("dasheng_base", "mispeech/dasheng-base"),
        ("mert_v1_95m", "m-a-p/MERT-v1-95M"),
    ]:
        dst_ws = ckpt_ws / alias
        marker = dst_ws / ".ready"
        if marker.is_file():
            continue
        loc = ckpt_tmp / alias
        snapshot_download(repo_id=repo, local_dir=str(loc))
        for f in sorted(loc.rglob("*")):
            if f.is_file() and ".cache" not in f.parts:
                rel = f.relative_to(loc)
                _safe_copy_to_workspace(f, dst_ws / rel)
        (ckpt_tmp / f"{alias}.ready").write_text("ok\n", encoding="utf-8")
        _safe_copy_to_workspace(ckpt_tmp / f"{alias}.ready", marker)
        print(f"[P4/P5] Cached {repo} -> {dst_ws}", flush=True)


def prepare_p6_arrhythmia_templates(scratch_dir: Path, ws_dir: Path) -> Path:
    out_json = scratch_dir / "datasets" / "p6_arrhythmia_templates.json"
    ws_json = ws_dir / "datasets" / "p6_arrhythmia_templates.json"
    if ws_json.is_file() and ws_json.stat().st_size > 1_000:
        print(f"[P6] Templates already staged at {ws_json}", flush=True)
        return ws_json

    raw_dir = scratch_dir / "raw" / "p6_nifeadb"
    raw_dir.mkdir(parents=True, exist_ok=True)
    recs = [
        ln.strip()
        for ln in _download_file(
            "https://physionet.org/files/nifeadb/1.0.0/RECORDS", raw_dir / "RECORDS"
        )
        .read_text()
        .splitlines()
        if ln.strip().startswith("ARR_")
    ]

    extracted_pac_bursts: list[list[float]] = []
    extracted_block_bursts: list[list[float]] = []
    extracted_tachy_bursts: list[list[float]] = []

    for rec in recs:
        try:
            for ext in (".hea", ".edf"):
                try:
                    _download_file(
                        f"https://physionet.org/files/nifeadb/1.0.0/{rec}{ext}",
                        raw_dir / f"{rec}{ext}",
                    )
                except Exception:
                    pass
            # Read abdominal ECG via pyedflib/wfdb or EDF binary headerless fallback
            edf_path = raw_dir / f"{rec}.edf"
            if not edf_path.is_file():
                continue
            record = wfdb.rdrecord(str(raw_dir / rec)) if (raw_dir / f"{rec}.dat").is_file() else None
            if record is None:
                # Parse EDF directly via pure numpy/struct header reader!
                sig, fs = _read_first_abdom_edf_channel(edf_path)
            else:
                sig, fs = record.p_signal[:, -1].astype(np.float64), float(record.fs)

            # High-frequency fetal QRS enhancement (18-45 Hz) + maternal cancellation envelope
            sos = scipy.signal.butter(4, [18.0 / (0.5 * fs), min(0.95, 48.0 / (0.5 * fs))], btype="bandpass", output="sos")
            filt = np.abs(scipy.signal.sosfiltfilt(sos, sig))
            p90 = float(np.percentile(filt, 92)) + 1e-8
            peaks, _ = scipy.signal.find_peaks(
                filt / p90, distance=max(1, int(0.24 * fs)), prominence=0.35
            )
            rr = np.diff(peaks) / float(fs)
            rr = rr[(rr >= 0.24) & (rr <= 1.45)]
            if rr.size < 16:
                continue
            med = float(np.median(rr))
            ratios = rr / max(0.28, med)
            for i in range(2, len(ratios) - 6):
                win = [round(float(x), 4) for x in ratios[i - 1 : i + 6]]
                if ratios[i] < 0.76 and ratios[i + 1] > 1.18:
                    extracted_pac_bursts.append(win)
                elif ratios[i] > 1.65 and ratios[i + 1] > 1.60:
                    extracted_block_bursts.append(win)
                elif all(0.48 <= x <= 0.74 for x in ratios[i : i + 5]):
                    extracted_tachy_bursts.append(win)
        except Exception:
            continue

    # Combine real NIFEA DB extracted ratio bursts with canonical clinical fetal arrhythmia templates
    payload = {
        "source": "PhysioNet NIFEA DB (nifeadb/1.0.0) real fetal arrhythmia fECG + clinical fetal cardiology templates",
        "n_nifeadb_pac_extracted": len(extracted_pac_bursts),
        "n_nifeadb_block_extracted": len(extracted_block_bursts),
        "n_nifeadb_tachy_extracted": len(extracted_tachy_bursts),
        "PREMATURE_ATRIAL_CONTRACTION": (
            extracted_pac_bursts[:40]
            + [
                [1.0, 0.62, 1.36, 1.0, 0.99, 0.65, 1.33],
                [1.0, 0.58, 1.40, 1.01, 1.0, 1.0, 1.0],
                [1.0, 0.66, 1.30, 0.67, 1.31, 0.65, 1.34],  # atrial bigeminy
                [1.0, 0.70, 1.28, 1.0, 0.60, 1.42, 1.0],
                [1.0, 0.55, 1.85, 1.02, 1.0, 0.57, 1.80],  # blocked PAC!
            ]
        ),
        "ATRIOVENTRICULAR_BLOCK": (
            extracted_block_bursts[:30]
            + [
                [1.0, 1.98, 2.02, 1.96, 2.04, 1.99, 2.01],  # 2:1 AV block
                [1.0, 1.12, 1.24, 1.92, 1.02, 1.14, 1.95],  # Wenckebach (Mobitz I)
                [1.0, 2.15, 2.10, 2.18, 2.12, 2.14, 2.08],  # severe AV block bradycardia
            ]
        ),
        "TOO_FAST": (
            extracted_tachy_bursts[:30]
            + [
                [0.58, 0.57, 0.58, 0.56, 0.57, 0.58, 0.57, 0.56, 0.58, 0.57],  # SVT ~240 BPM
                [0.64, 0.63, 0.64, 0.62, 0.63, 0.64, 0.63, 0.63, 0.64, 0.62],  # SVT ~220 BPM
                [1.0, 0.95, 0.60, 0.59, 0.58, 0.59, 0.58, 0.59, 0.60, 0.59],  # paroxysmal SVT onset
            ]
        ),
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    _safe_copy_to_workspace(out_json, ws_json)
    print(
        f"[P6] Saved fetal arrhythmia templates (PAC={len(payload['PREMATURE_ATRIAL_CONTRACTION'])}, "
        f"AVB={len(payload['ATRIOVENTRICULAR_BLOCK'])}, SVT={len(payload['TOO_FAST'])}) -> {ws_json}",
        flush=True,
    )
    return ws_json


def _read_first_abdom_edf_channel(edf_path: Path) -> tuple[np.ndarray, float]:
    """Minimal pure-Python EDF reader returning `(abdom_channel_float64, fs)`."""
    with open(edf_path, "rb") as f:
        hdr = f.read(256)
        n_recs = int(hdr[236:244].decode("ascii").strip())
        rec_dur = float(hdr[244:252].decode("ascii").strip())
        n_sigs = int(hdr[252:256].decode("ascii").strip())
        labels = [f.read(16).decode("ascii", errors="ignore").strip() for _ in range(n_sigs)]
        f.seek(256 + n_sigs * (16 + 80 + 8 + 8 + 8 + 8 + 8 + 80))
        n_samps = [int(f.read(8).decode("ascii").strip()) for _ in range(n_sigs)]
        f.seek(256 + n_sigs * 256)
        raw = np.frombuffer(f.read(), dtype="<i2")

    ch_idx = next((i for i, lb in enumerate(labels) if "ABD" in lb.upper() or i > 0), 0)
    per_rec = sum(n_samps)
    n_valid_recs = min(n_recs if n_recs > 0 else raw.size // per_rec, raw.size // per_rec)
    raw = raw[: n_valid_recs * per_rec].reshape(n_valid_recs, per_rec)
    offset = sum(n_samps[:ch_idx])
    ch = raw[:, offset : offset + n_samps[ch_idx]].reshape(-1).astype(np.float64)
    fs = float(n_samps[ch_idx]) / max(1e-6, rec_dur)
    return ch, fs


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Prepare and stage P1-P6 transfer datasets & models.")
    parser.add_argument("--scratch-dir", type=Path, default=Path("/scratch/hs2_transfer_build"))
    parser.add_argument("--workspace-dir", type=Path, default=Path("/workspace/hs2_transfer"))
    parser.add_argument("--only", choices=("all", "base", "p1", "p2", "p3", "p4p5", "p6"), default="all")
    args = parser.parse_args(argv)

    args.scratch_dir.mkdir(parents=True, exist_ok=True)
    args.workspace_dir.mkdir(parents=True, exist_ok=True)

    if args.only in ("all", "base"):
        stage_curated_and_v1_baselines(args.scratch_dir, args.workspace_dir)
    if args.only in ("all", "p4p5"):
        prepare_p4_p5_checkpoints(args.scratch_dir, args.workspace_dir)
    if args.only in ("all", "p6"):
        prepare_p6_arrhythmia_templates(args.scratch_dir, args.workspace_dir)
    if args.only in ("all", "p2"):
        prepare_p2_fetal_doppler(args.scratch_dir, args.workspace_dir)
    if args.only in ("all", "p3"):
        prepare_p3_pooled_pcg_and_p2_quality(args.scratch_dir, args.workspace_dir)
    if args.only in ("all", "p1"):
        prepare_p1_vge_doppler(args.scratch_dir, args.workspace_dir)

    print("[prepare_transfer_data] All requested stages completed!", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
