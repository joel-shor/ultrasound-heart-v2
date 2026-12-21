#!/usr/bin/env python3
"""Cedar GPU launcher for P1-P6 transfer-learning experiments (`<= 10` concurrent GPUs)."""

from __future__ import annotations

import argparse
import json
import sys
from datetime import UTC, datetime
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from heartsounds.deploy.cedar_runner import (  # noqa: E402
    DEFAULT_CEDAR_GPU_CLUSTERS,
    DEFAULT_CEDAR_WORKSPACE,
    MAX_CONCURRENT_CEDAR_GPUS,
    CedarJobSpec,
    count_active_cedar_gpus,
    run_cedar_wave,
    stage_repo_and_venv,
)


def _slug_name(prefix: str, stamp: str) -> str:
    clean = prefix.lower().replace("_", "-")
    return f"hs2-{clean}-{stamp}"[:62].rstrip("-")


def build_smoke_spec(stamp: str) -> CedarJobSpec:
    return CedarJobSpec(
        exp_name="cedar_h200_smoke",
        job_name=_slug_name("smoke", stamp),
        python_module="heartsounds.deploy.hello",
        module_args=(
            "--data-dir",
            "/scratch/hs2_data/v2_curated",
            "--results-dir",
            "/output",
        ),
        required_datasets=("v2_curated",),
        gpus=1,
        cpu="8",
        ram="32Gi",
        shared_ram="8Gi",
        max_runtime="30m",
        min_runtime="10m",
    )


def build_stage_a_specs(stamp: str) -> list[CedarJobSpec]:
    vge = "/scratch/hs2_data/p1_vge_doppler.parquet"
    all_ext = (
        "/scratch/hs2_data/p1_vge_doppler.parquet,"
        "/scratch/hs2_data/p2_fetal_doppler.parquet,"
        "/scratch/hs2_data/p3_pooled_pcg.parquet"
    )
    return [
        CedarJobSpec(
            exp_name="stage_a_2d_vge",
            job_name=_slug_name("sa-2d-vge", stamp),
            python_module="heartsounds.models.pretrain",
            module_args=(
                "--config",
                "configs/p1_2d_convnext_vge_ssl.yaml",
                "--external-parquet",
                vge,
                "--epochs",
                "14",
                "--max-records",
                "12000",
                "--output-ckpt",
                "/output/stage_a_2d_vge.pt",
            ),
            required_datasets=("p1_vge_doppler.parquet",),
            max_runtime="2h",
            min_runtime="45m",
        ),
        CedarJobSpec(
            exp_name="stage_a_1d_vge",
            job_name=_slug_name("sa-1d-vge", stamp),
            python_module="heartsounds.models.pretrain",
            module_args=(
                "--config",
                "configs/p1_1d_waveform_vge_ssl.yaml",
                "--external-parquet",
                vge,
                "--epochs",
                "14",
                "--max-records",
                "12000",
                "--output-ckpt",
                "/output/stage_a_1d_vge.pt",
            ),
            required_datasets=("p1_vge_doppler.parquet",),
            max_runtime="2h",
            min_runtime="45m",
        ),
        CedarJobSpec(
            exp_name="stage_a_2d_vge_pcg",
            job_name=_slug_name("sa-2d-vge-pcg", stamp),
            python_module="heartsounds.models.pretrain",
            module_args=(
                "--config",
                "configs/p3_2d_convnext_pcg_doppler.yaml",
                "--external-parquet",
                all_ext,
                "--epochs",
                "14",
                "--max-records",
                "16000",
                "--output-ckpt",
                "/output/stage_a_2d_vge_pcg.pt",
            ),
            required_datasets=(
                "p1_vge_doppler.parquet",
                "p2_fetal_doppler.parquet",
                "p3_pooled_pcg.parquet",
            ),
            max_runtime="2h",
            min_runtime="45m",
        ),
        CedarJobSpec(
            exp_name="stage_a_1d_vge_pcg",
            job_name=_slug_name("sa-1d-vge-pcg", stamp),
            python_module="heartsounds.models.pretrain",
            module_args=(
                "--config",
                "configs/p3_1d_waveform_pcg_doppler.yaml",
                "--external-parquet",
                all_ext,
                "--epochs",
                "14",
                "--max-records",
                "16000",
                "--output-ckpt",
                "/output/stage_a_1d_vge_pcg.pt",
            ),
            required_datasets=(
                "p1_vge_doppler.parquet",
                "p2_fetal_doppler.parquet",
                "p3_pooled_pcg.parquet",
            ),
            max_runtime="2h",
            min_runtime="45m",
        ),
        CedarJobSpec(
            exp_name="stage_a_eat_base_doppler",
            job_name=_slug_name("sa-eat-cp", stamp),
            python_module="heartsounds.models.pretrain",
            module_args=(
                "--config",
                "configs/p4_eat_base_doppler_cp.yaml",
                "--external-parquet",
                all_ext,
                "--epochs",
                "8",
                "--max-records",
                "12000",
                "--output-ckpt",
                "/output/stage_a_eat_base_doppler.pt",
            ),
            required_datasets=(
                "p1_vge_doppler.parquet",
                "p2_fetal_doppler.parquet",
                "p3_pooled_pcg.parquet",
            ),
            required_weights=("eat_base_pretrain",),
            max_runtime="2h",
            min_runtime="45m",
        ),
        CedarJobSpec(
            exp_name="stage_a_dasheng_base_doppler",
            job_name=_slug_name("sa-dasheng-cp", stamp),
            python_module="heartsounds.models.pretrain",
            module_args=(
                "--config",
                "configs/p4_dasheng_base_doppler_cp.yaml",
                "--external-parquet",
                all_ext,
                "--epochs",
                "8",
                "--max-records",
                "12000",
                "--output-ckpt",
                "/output/stage_a_dasheng_base_doppler.pt",
            ),
            required_datasets=(
                "p1_vge_doppler.parquet",
                "p2_fetal_doppler.parquet",
                "p3_pooled_pcg.parquet",
            ),
            required_weights=("dasheng_base",),
            max_runtime="2h",
            min_runtime="45m",
        ),
        CedarJobSpec(
            exp_name="stage_a_m2d_vit_doppler",
            job_name=_slug_name("sa-m2d-cp", stamp),
            python_module="heartsounds.models.pretrain",
            module_args=(
                "--config",
                "configs/p4_m2d_vit_doppler_cp.yaml",
                "--external-parquet",
                all_ext,
                "--epochs",
                "8",
                "--max-records",
                "12000",
                "--output-ckpt",
                "/output/stage_a_m2d_vit_doppler.pt",
            ),
            required_datasets=(
                "p1_vge_doppler.parquet",
                "p2_fetal_doppler.parquet",
                "p3_pooled_pcg.parquet",
            ),
            required_weights=("m2d_vit_base_mr7.pth",),
            max_runtime="2h",
            min_runtime="45m",
        ),
    ]


def _cv_spec(
    exp_name: str,
    cfg_rel: str,
    stamp: str,
    *,
    datasets: tuple[str, ...] = ("v2_curated",),
    weights: tuple[str, ...] = (),
    stage_a: tuple[str, ...] = (),
) -> CedarJobSpec:
    return CedarJobSpec(
        exp_name=exp_name,
        job_name=_slug_name(exp_name, stamp),
        python_module="heartsounds.training.run_cv",
        module_args=("--config", cfg_rel, "--output-dir", "/output"),
        required_datasets=datasets,
        required_weights=weights,
        required_stage_a=stage_a,
        max_runtime="5h",
        min_runtime="1h",
    )


def build_wave1_specs(stamp: str) -> list[CedarJobSpec]:
    """Wave 1: 10 single-GPU 5-fold CV jobs (P1, P2, P3, P6, CardioPHON, PaPaGei)."""
    return [
        _cv_spec(
            "p1_2d_convnext_vge_ssl",
            "configs/p1_2d_convnext_vge_ssl.yaml",
            stamp,
            stage_a=("stage_a_2d_vge.pt",),
        ),
        _cv_spec(
            "p1_1d_waveform_vge_ssl",
            "configs/p1_1d_waveform_vge_ssl.yaml",
            stamp,
            stage_a=("stage_a_1d_vge.pt",),
        ),
        _cv_spec(
            "p2_2d_convnext_fetal_qual",
            "configs/p2_2d_convnext_fetal_qual.yaml",
            stamp,
            datasets=("v2_curated", "p2_fetal_doppler.parquet", "p2_quality_cotrain.parquet"),
        ),
        _cv_spec(
            "p2_1d_waveform_fetal_qual",
            "configs/p2_1d_waveform_fetal_qual.yaml",
            stamp,
            datasets=("v2_curated", "p2_fetal_doppler.parquet", "p2_quality_cotrain.parquet"),
        ),
        _cv_spec(
            "p3_2d_convnext_pcg_doppler",
            "configs/p3_2d_convnext_pcg_doppler.yaml",
            stamp,
            datasets=("v2_curated", "p2_quality_cotrain.parquet"),
            stage_a=("stage_a_2d_vge_pcg.pt",),
        ),
        _cv_spec(
            "p3_1d_waveform_pcg_doppler",
            "configs/p3_1d_waveform_pcg_doppler.yaml",
            stamp,
            datasets=("v2_curated", "p2_quality_cotrain.parquet"),
            stage_a=("stage_a_1d_vge_pcg.pt",),
        ),
        _cv_spec(
            "p6_2d_convnext_synth_arr",
            "configs/p6_2d_convnext_synth_arr.yaml",
            stamp,
            datasets=("v2_curated", "p6_arrhythmia_templates.json"),
        ),
        _cv_spec(
            "p6_1d_waveform_synth_arr",
            "configs/p6_1d_waveform_synth_arr.yaml",
            stamp,
            datasets=("v2_curated", "p6_arrhythmia_templates.json"),
        ),
        _cv_spec(
            "p5_cardiophon_4khz_mil",
            "configs/p5_cardiophon_4khz_mil.yaml",
            stamp,
            weights=("cardiophon_4khz.pth",),
        ),
        _cv_spec(
            "p5_papagei_envelope_mil",
            "configs/p5_papagei_envelope_mil.yaml",
            stamp,
            weights=("papagei_s.pt",),
        ),
    ]


def build_wave2_specs(stamp: str) -> list[CedarJobSpec]:
    """Wave 2: 6 single-GPU 5-fold CV jobs (P4 pure-SSL ViTs, P5 MERT-95M, and additive P-Combo)."""
    return [
        _cv_spec(
            "p4_eat_base_doppler_cp",
            "configs/p4_eat_base_doppler_cp.yaml",
            stamp,
            weights=("eat_base_pretrain",),
            stage_a=("stage_a_eat_base_doppler.pt",),
        ),
        _cv_spec(
            "p4_dasheng_base_doppler_cp",
            "configs/p4_dasheng_base_doppler_cp.yaml",
            stamp,
            weights=("dasheng_base",),
            stage_a=("stage_a_dasheng_base_doppler.pt",),
        ),
        _cv_spec(
            "p4_m2d_vit_doppler_cp",
            "configs/p4_m2d_vit_doppler_cp.yaml",
            stamp,
            weights=("m2d_vit_base_mr7.pth",),
            stage_a=("stage_a_m2d_vit_doppler.pt",),
        ),
        _cv_spec(
            "p5_mert_95m_rhythm_mil",
            "configs/p5_mert_95m_rhythm_mil.yaml",
            stamp,
            weights=("mert_v1_95m",),
        ),
        _cv_spec(
            "p_combo_2d_best",
            "configs/p_combo_2d_best.yaml",
            stamp,
            datasets=(
                "v2_curated",
                "p2_quality_cotrain.parquet",
                "p6_arrhythmia_templates.json",
            ),
            stage_a=("stage_a_2d_vge_pcg.pt",),
        ),
        _cv_spec(
            "p_combo_1d_best",
            "configs/p_combo_1d_best.yaml",
            stamp,
            datasets=(
                "v2_curated",
                "p2_quality_cotrain.parquet",
                "p6_arrhythmia_templates.json",
            ),
            stage_a=("stage_a_1d_vge_pcg.pt",),
        ),
    ]


def _is_already_done(spec: CedarJobSpec, ws_root: Path) -> bool:
    if spec.exp_name.startswith("stage_a_"):
        return (ws_root / "stage_a_checkpoints" / f"{spec.exp_name}.pt").is_file()
    rdir = ws_root / "runs" / spec.exp_name
    return (
        (rdir / "oof_predictions.parquet").is_file()
        and (rdir / "test_predictions.parquet").is_file()
        and (rdir / "metrics.json").is_file()
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Launch P1-P6 experiments on Cedar GPUs (<= 10 GPUs).")
    parser.add_argument("--check", action="store_true", help="Print active Cedar GPU count & exit")
    parser.add_argument("--stage-only", action="store_true", help="Stage repo + venv to /workspace")
    parser.add_argument("--rebuild-venv", action="store_true", help="Force rebuild of venv tarball")
    parser.add_argument("--smoke", action="store_true", help="Run 1-GPU H200 smoke test")
    parser.add_argument("--wave", choices=("stage_a", "wave1", "wave2", "all"), default=None)
    parser.add_argument("--only-exps", type=str, default=None, help="Comma-separated exp_name filter")
    parser.add_argument("--max-gpus", type=int, default=MAX_CONCURRENT_CEDAR_GPUS)
    parser.add_argument("--workspace", default=DEFAULT_CEDAR_WORKSPACE)
    parser.add_argument("--workspace-root", type=Path, default=Path("/workspace/hs2_transfer"))
    parser.add_argument("--local-runs-dir", type=Path, default=REPO_ROOT / "outputs" / "runs")
    parser.add_argument("--skip-completed", action="store_true", default=True)
    parser.add_argument("--submit", action="store_true", help="Actually submit to Cedar")
    args = parser.parse_args(argv)

    if args.max_gpus > MAX_CONCURRENT_CEDAR_GPUS or args.max_gpus < 1:
        raise ValueError(f"--max-gpus must be in 1..{MAX_CONCURRENT_CEDAR_GPUS}")

    if args.check:
        active = count_active_cedar_gpus()
        print(f"[cedar] Active GPUs={active} / MaxAllowed={MAX_CONCURRENT_CEDAR_GPUS}")
        return 0

    ws_code, ws_venv = stage_repo_and_venv(
        REPO_ROOT,
        workspace_root=args.workspace_root,
        rebuild_venv_archive=args.rebuild_venv,
    )
    print(f"[cedar] Staged code={ws_code} venv={ws_venv}", flush=True)
    if args.stage_only:
        return 0

    stamp = datetime.now(tz=UTC).strftime("%m%d-%H%M%S")
    waves_to_run: list[tuple[str, list[CedarJobSpec]]] = []
    if args.smoke:
        waves_to_run.append(("smoke", [build_smoke_spec(stamp)]))
    elif args.wave == "stage_a":
        waves_to_run.append(("stage_a", build_stage_a_specs(stamp)))
    elif args.wave == "wave1":
        waves_to_run.append(("wave1", build_wave1_specs(stamp)))
    elif args.wave == "wave2":
        waves_to_run.append(("wave2", build_wave2_specs(stamp)))
    elif args.wave == "all":
        waves_to_run.extend(
            [
                ("stage_a", build_stage_a_specs(stamp)),
                ("wave1", build_wave1_specs(stamp)),
                ("wave2", build_wave2_specs(stamp)),
            ]
        )
    else:
        parser.error("Specify one of --check, --stage-only, --smoke, or --wave")

    filter_set = (
        {x.strip() for x in args.only_exps.split(",") if x.strip()} if args.only_exps else None
    )
    if filter_set is not None and args.wave == "all":
        merged_specs: list[CedarJobSpec] = []
        for _, sp_list in waves_to_run:
            merged_specs.extend([s for s in sp_list if s.exp_name in filter_set])
        waves_to_run = [("selected_exps", merged_specs)]

    all_results: dict[str, dict[str, object]] = {}
    for w_name, specs in waves_to_run:
        filtered = [s for s in specs if (filter_set is None or s.exp_name in filter_set)]
        if args.skip_completed and not args.smoke:
            before = len(filtered)
            filtered = [s for s in filtered if not _is_already_done(s, args.workspace_root)]
            if before != len(filtered):
                print(
                    f"[cedar:{w_name}] Skipped {before - len(filtered)} already-completed specs",
                    flush=True,
                )
        if not filtered:
            print(f"[cedar:{w_name}] Nothing left to run.", flush=True)
            continue

        if not args.submit:
            print(f"[dry-run:{w_name}] Would run {len(filtered)} jobs (<= {args.max_gpus} GPUs):")
            for s in filtered:
                print(f"  - {s.job_name}: {s.python_module} {' '.join(s.module_args)}")
            continue

        print(f"\n=== Launching Cedar Wave `{w_name}` ({len(filtered)} jobs, max_gpus={args.max_gpus}) ===", flush=True)
        res = run_cedar_wave(
            filtered,
            ws_code_tar=ws_code,
            ws_venv_tar=ws_venv,
            workspace_root=args.workspace_root,
            local_runs_dir=args.local_runs_dir,
            workspace=args.workspace,
            clusters=DEFAULT_CEDAR_GPU_CLUSTERS,
            max_gpus=args.max_gpus,
        )
        all_results[w_name] = res
        failed = [k for k, v in res.items() if v.get("exit_code") not in (0, "0")]
        if failed and w_name == "stage_a":
            raise RuntimeError(f"Stage-A jobs failed: {failed}")

    if args.submit:
        ledger_path = args.workspace_root / f"cedar_run_ledger_{stamp}.json"
        ledger_path.write_text(json.dumps(all_results, indent=2) + "\n", encoding="utf-8")
        print(f"[cedar] Saved wave execution ledger -> {ledger_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
