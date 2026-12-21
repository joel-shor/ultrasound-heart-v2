"""Unit tests for P1-P6 external datasets, synthetic arrhythmia engine, and new MIL architectures."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from heartsounds.config import ExperimentConfig, ModelConfig, OptimConfig, load_experiment_config
from heartsounds.data.external_datasets import (
    ExternalSSLWaveformDataset,
    apply_domain_speed_shift,
    resample_to_target_sr,
    slice_waveform_windows,
    validate_external_waveform_df,
)
from heartsounds.data.synth_arrhythmia import (
    DEFAULT_TEMPLATES,
    build_fold_synthetic_home_abnormals,
    synthesize_arrhythmia_on_waveform,
)
from heartsounds.data.torch_dataset import HeartSoundsDataset, masked_waveform_collate
from heartsounds.models.domain_wildcards_mil import (
    load_cardiophon_weights,
    load_papagei_weights,
)
from heartsounds.models.pretrain import (
    extract_ssl_backbone_state,
    load_stage_a_checkpoint,
    run_masked_ssl_on_loader,
)
from heartsounds.models.registry import build_model
from heartsounds.models.ssl_transformer_mil import load_pure_ssl_vit_weights


def _make_clean_fetal_doppler_mock(duration_s: float = 14.0, sr: int = 4000, bpm: float = 142.0) -> np.ndarray:
    n = int(round(duration_s * sr))
    t = np.arange(n, dtype=np.float32) / float(sr)
    rng = np.random.default_rng(123)
    carrier = np.sin(2.0 * np.pi * 220.0 * t) + 0.5 * np.sin(2.0 * np.pi * 340.0 * t)
    period_s = 60.0 / bpm
    env = np.zeros_like(t)
    bt = 0.3
    while bt < duration_s - 0.2:
        env += np.exp(-0.5 * ((t - bt) / 0.045) ** 2)
        bt += period_s
    noise = 0.04 * rng.standard_normal(n, dtype=np.float32)
    return (carrier * env + noise).astype(np.float32)


def test_external_resample_and_speed_shift(tmp_path: Path) -> None:
    sig_16k = np.sin(2.0 * np.pi * 120.0 * (np.arange(16000 * 5, dtype=np.float32) / 16000.0))
    sig_4k = resample_to_target_sr(sig_16k, 16000, 4000)
    assert sig_4k.size == 20000

    wins = slice_waveform_windows(sig_4k, sample_rate=4000, min_seconds=3.0, max_window_seconds=20.0)
    assert len(wins) == 1

    rng = np.random.default_rng(7)
    shifted = apply_domain_speed_shift(wins[0], "adult_to_fetal", rng, sample_rate=4000)
    assert shifted.size >= 4000

    df = validate_external_waveform_df(
        pd.DataFrame(
            [
                {
                    "recording_id": "ext_0",
                    "source_dataset": "vge_precordial",
                    "modality": "cw_doppler_cardiac",
                    "speed_shift_mode": "adult_to_fetal",
                    "quality_label": 0.9,
                    "ectopy_label": 0.0,
                    "duration_s": 5.0,
                    "samples": wins[0],
                }
            ]
        )
    )
    pq_path = tmp_path / "ext.parquet"
    df.to_parquet(pq_path, index=False)
    ds = ExternalSSLWaveformDataset(pq_path, window_seconds=4.0, seed=11)
    wav, lbl, _, rid, _, _, _ = ds[0]
    assert rid == "ext_0"
    assert lbl == 0.0
    assert wav.size <= 16000


def test_p6_synthetic_arrhythmia_leak_free() -> None:
    clean = _make_clean_fetal_doppler_mock(duration_s=15.0)
    rng = np.random.default_rng(99)
    for sub in ("PREMATURE_ATRIAL_CONTRACTION", "ATRIOVENTRICULAR_BLOCK", "TOO_FAST"):
        warped = synthesize_arrhythmia_on_waveform(clean, DEFAULT_TEMPLATES[sub], rng)
        assert warped is not None
        assert warped.dtype == np.float32
        assert warped.size > 4000 * 6

    train_df = pd.DataFrame(
        [
            {
                "recording_id": f"rec_norm_{i}",
                "waveform_md5": f"md5_{i}",
                "primary_raw_gcs_uri": f"gs://data-raw-dualregion/normal/normals-20241116/p{i}/clip.m4a",
                "curated_label": 0 if i < 8 else 1,
                "curated_subtype": "NORMAL" if i < 8 else "ABNORMAL_GENERIC",
                "patient_group": f"grp_{i}",
                "duration_s": 15.0,
                "sample_rate": 4000,
                "split": "fold_0",
                "samples": clean.copy(),
            }
            for i in range(10)
        ]
    )
    val_orig = train_df.iloc[:2].copy(deep=True)
    aug_df = build_fold_synthetic_home_abnormals(
        train_df, synth_fraction=0.5, templates_path=None, seed=42
    )
    assert len(aug_df) > len(train_df)
    synth_only = aug_df.iloc[len(train_df) :]
    assert bool((synth_only["curated_label"] == 1).all())
    assert np.array_equal(val_orig.iloc[0]["samples"], clean)


def test_p4_p5_architectures_and_stage_a_ssl(tmp_path: Path) -> None:
    wav = torch.randn(2, 24000)
    lens = torch.tensor([24000, 16000], dtype=torch.long)

    configs_to_check = [
        ModelConfig(
            name="spec_tempogram_mil",
            channels=32,
            pretrained=False,
            init_mode="scratch",
            backbone="convnext_tiny.fb_in22k",
            n_mels=64,
            decoupled_tempogram=True,
            freq_subbands=2,
            temporal_gru=True,
            aux_quality_head=True,
            aux_ectopy_head=True,
        ),
        ModelConfig(
            name="waveform_mil",
            channels=32,
            pretrained=False,
            init_mode="scratch",
            inst_freq_channel=True,
            aux_quality_head=True,
            aux_ectopy_head=True,
        ),
        ModelConfig(
            name="ssl_transformer_mil",
            channels=32,
            pretrained=False,
            init_mode="scratch",
            backbone="eat_base",
            n_mels=96,
            freq_subbands=3,
        ),
        ModelConfig(
            name="ssl_transformer_mil",
            channels=32,
            pretrained=False,
            init_mode="scratch",
            backbone="dasheng_base",
            n_mels=64,
            freq_subbands=1,
        ),
        ModelConfig(
            name="cardiophon_mil",
            channels=32,
            pretrained=False,
            init_mode="scratch",
        ),
        ModelConfig(
            name="papagei_envelope_mil",
            channels=32,
            pretrained=False,
            init_mode="scratch",
        ),
        ModelConfig(
            name="mert_rhythm_mil",
            channels=32,
            pretrained=False,
            init_mode="scratch",
        ),
    ]

    for mcfg in configs_to_check:
        model = build_model(mcfg)
        out = model(wav, lens)
        assert out["logits"].shape == (2,)
        assert torch.isfinite(out["logits"]).all()
        if mcfg.aux_quality_head:
            assert out["quality_logits"].shape == (2,)
        if mcfg.aux_ectopy_head:
            assert out["ectopy_logits"].shape == (2,)

    # Verify Stage-A SSL save -> load roundtrip on SSLTransformerMILNet
    ssl_mcfg = configs_to_check[2]
    ssl_model = build_model(ssl_mcfg)
    mock_df = pd.DataFrame(
        [
            {
                "recording_id": f"r{i}",
                "split": "fold_0",
                "patient_group": f"g{i}",
                "curated_label": i % 2,
                "curated_subtype": "NORMAL" if i % 2 == 0 else "ABNORMAL_GENERIC",
                "samples": np.random.randn(16000).astype(np.float32),
            }
            for i in range(4)
        ]
    )
    ds = HeartSoundsDataset(mock_df, window_seconds=4.0, is_train=True)
    loader = DataLoader(ds, batch_size=2, collate_fn=masked_waveform_collate)
    ecfg = ExperimentConfig(
        name="ut_ssl",
        model=ssl_mcfg,
        optim=OptimConfig(ssl_epochs=1, ssl_lr=1e-3, mixed_precision=False),
    )
    losses = run_masked_ssl_on_loader(
        ssl_model, loader, ecfg, torch.device("cpu"), epochs=1, ssl_lr=1e-3, tag="UT"
    )
    assert len(losses) == 1
    ckpt_file = tmp_path / "stage_a_ut.pt"
    torch.save({"ssl_backbone_state": extract_ssl_backbone_state(ssl_model)}, ckpt_file)
    fresh = build_model(ssl_mcfg)
    n_loaded = load_stage_a_checkpoint(fresh, ckpt_file)
    assert n_loaded > 10


def test_real_cached_checkpoint_loaders_and_yaml_configs() -> None:
    """Verify all 16 P1-P6 YAML configs parse cleanly and cached weights load 1-to-1."""
    cfg_dir = Path(__file__).resolve().parents[1] / "configs"
    for yml in sorted(cfg_dir.glob("p*.yaml")):
        cfg = load_experiment_config(yml)
        assert cfg.name == yml.stem

    scratch_w = Path("/scratch/hs2_transfer_build/pretrained_weights")
    ws_weights = (
        scratch_w
        if (scratch_w / "cardiophon_4khz.pth").is_file()
        else Path("/workspace/hs2_transfer/pretrained_weights")
    )
    m2d_p = Path("/workspace/hs2_transfer/pretrained_weights/m2d_vit_base_mr7.pth")
    if (ws_weights / "cardiophon_4khz.pth").is_file():
        m_cp = build_model(ModelConfig(name="cardiophon_mil", channels=32, pretrained=False))
        assert load_cardiophon_weights(m_cp.backbone, ws_weights / "cardiophon_4khz.pth") == 18

    if (ws_weights / "papagei_s.pt").is_file():
        m_ppg = build_model(ModelConfig(name="papagei_envelope_mil", channels=32, pretrained=False))
        assert load_papagei_weights(m_ppg.encoder, ws_weights / "papagei_s.pt") > 200

    for variant, fname in [
        ("eat_base", "eat_base_pretrain"),
        ("dasheng_base", "dasheng_base"),
        ("m2d_vit_base", "m2d_vit_base_mr7.pth"),
    ]:
        p = m2d_p if fname.startswith("m2d_") else (ws_weights / fname)
        if p.exists():
            m_vit = build_model(
                ModelConfig(
                    name="ssl_transformer_mil",
                    backbone=variant,
                    n_mels=64 if variant == "dasheng_base" else 96,
                    channels=32,
                    pretrained=True,
                    pretrained_ckpt_path=None,
                )
            )
            n_t = load_pure_ssl_vit_weights(m_vit.encoder, p)
            assert n_t >= 148


def test_recording_source_shortcut_audit_separates_home_and_clinical() -> None:
    """Ensure `/normal/` home abnormals and `/abnormal/` clinical abnormals are strictly separated."""
    import importlib.util

    eval_path = Path(__file__).resolve().parents[1] / "scripts" / "evaluate_all.py"
    spec = importlib.util.spec_from_file_location("evaluate_all", eval_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    df = pd.DataFrame(
        [
            {"recording_id": "n1", "y_true": 0, "y_prob": 0.05},
            {"recording_id": "n2", "y_true": 0, "y_prob": 0.15},
            {"recording_id": "n3", "y_true": 0, "y_prob": 0.25},
            {"recording_id": "h1", "y_true": 1, "y_prob": 0.10},  # missed home abnormal
            {"recording_id": "c1", "y_true": 1, "y_prob": 0.95},  # detected clinical abnormal
        ]
    )
    uris = {
        "n1": "gs://data-raw-dualregion/normal/normals-20241116/a.m4a",
        "n2": "gs://data-raw-dualregion/normal/normals-20241116/b.m4a",
        "n3": "gs://data-raw-dualregion/normal/normals-20241116/c.m4a",
        "h1": "gs://data-raw-dualregion/normal/normals-20241116/p1_ABNORMAL.MOV",
        "c1": "gs://data-raw-dualregion/abnormal/20241120/PAC_1.m4a",
    }
    aud = mod.compute_recording_source_shortcut_audit(df, df, uris)
    assert aud["n_oof_home_abn"] == 1
    assert aud["n_oof_clinical_abn"] == 1
    assert aud["oof_clinical_abn_roc_auc"] == 1.0
    assert abs(aud["oof_home_abn_roc_auc"] - (1.0 / 3.0)) < 1e-4
    assert aud["shortcut_safe"] is False
