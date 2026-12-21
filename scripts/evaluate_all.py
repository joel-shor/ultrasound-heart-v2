#!/usr/bin/env python3
"""Run multi-model fusion + Evaluation 1 (Binary) + Shortcut Audit + Evaluation 2 (Triage)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from heartsounds.eval.ensemble import (  # noqa: E402
    build_all_ensembles_and_ablations,
    fit_nested_simplex_logit_blend,
    fit_nested_stacker,
)
from heartsounds.eval.metrics import (  # noqa: E402
    evaluate_binary_suite,
    oof_composite,
    paired_cluster_bootstrap_delta,
    per_fold_oof_summary,
)
from heartsounds.eval.plots import (  # noqa: E402
    plot_confusion_and_subtypes,
    plot_roc_and_pr_frontiers,
    plot_triage_coverage_tradeoff,
)
from heartsounds.eval.shortcut_audit import (  # noqa: E402
    build_home_folder_lookup,
    compute_shortcut_audit,
)
from heartsounds.eval.triage import evaluate_triage_suite  # noqa: E402
from heartsounds.schema import PREDICTION_COLUMNS, validate_prediction_df  # noqa: E402
from heartsounds.storage.gcs import (  # noqa: E402
    CURATED_GCS_ROOT,
    DEFAULT_GCP_PROJECT,
    upload_directory_to_gcs,
)

TRANSFER_V2_CANDIDATES: tuple[str, ...] = (
    "p1_2d_convnext_vge_ssl",
    "p1_1d_waveform_vge_ssl",
    "p2_2d_convnext_fetal_qual",
    "p2_1d_waveform_fetal_qual",
    "p3_2d_convnext_pcg_doppler",
    "p3_1d_waveform_pcg_doppler",
    "p4_eat_base_doppler_cp",
    "p4_dasheng_base_doppler_cp",
    "p4_m2d_vit_doppler_cp",
    "p5_cardiophon_4khz_mil",
    "p5_papagei_envelope_mil",
    "p5_mert_95m_rhythm_mil",
    "p6_2d_convnext_synth_arr",
    "p6_1d_waveform_synth_arr",
    "p_combo_2d_best",
    "p_combo_1d_best",
)


def _load_v1_baselines_from_master(
    v1_dir: Path,
) -> tuple[dict[str, pd.DataFrame], dict[str, pd.DataFrame]]:
    """Reconstruct standardized `v1` baseline prediction tables from archived master parquets."""
    oof_p = v1_dir / "oof_predictions.parquet"
    tst_p = v1_dir / "test_predictions.parquet"
    if not (oof_p.is_file() and tst_p.is_file()):
        return {}, {}

    m_oof = pd.read_parquet(oof_p)
    m_tst = pd.read_parquet(tst_p)
    keep_names = (
        "v1_2d_convnext_tiny_scratch",
        "v1_2d_convnext_tiny_doppler_ssl",
        "v1_1d_waveform_scratch",
        "v1_1d_waveform_doppler_ssl",
        "v1_best_2d_plus_1d_logit_blend",
    )
    oof_out: dict[str, pd.DataFrame] = {}
    tst_out: dict[str, pd.DataFrame] = {}
    base_cols = ["recording_id", "split", "patient_group", "y_true", "curated_subtype"]
    for name in keep_names:
        col = f"prob_{name}"
        if col in m_oof.columns and col in m_tst.columns:
            odf = m_oof[base_cols].copy()
            odf["y_prob"] = np.clip(m_oof[col].to_numpy(dtype=np.float64), 1e-6, 1.0 - 1e-6)
            tdf = m_tst[base_cols].copy()
            tdf["y_prob"] = np.clip(m_tst[col].to_numpy(dtype=np.float64), 1e-6, 1.0 - 1e-6)
            oof_out[name] = validate_prediction_df(odf.loc[:, list(PREDICTION_COLUMNS)])
            tst_out[name] = validate_prediction_df(tdf.loc[:, list(PREDICTION_COLUMNS)])
    return oof_out, tst_out


def _discover_model_runs(
    runs_root: Path,
    *,
    suite: str = "v0",
    v1_baselines_dir: Path | None = None,
) -> tuple[
    dict[str, pd.DataFrame],
    dict[str, pd.DataFrame],
    dict[str, pd.DataFrame],
    dict[str, tuple[pd.DataFrame, pd.DataFrame]],
]:
    oof_map: dict[str, pd.DataFrame] = {}
    tst_map: dict[str, pd.DataFrame] = {}
    quar_map: dict[str, pd.DataFrame] = {}
    qual_map: dict[str, tuple[pd.DataFrame, pd.DataFrame]] = {}

    if suite == "transfer_v2":
        if v1_baselines_dir is not None:
            v1_o, v1_t = _load_v1_baselines_from_master(v1_baselines_dir)
            oof_map.update(v1_o)
            tst_map.update(v1_t)
        candidates = [(k, runs_root / k) for k in TRANSFER_V2_CANDIDATES]
    elif suite == "v1":
        candidates = [
            ("v1_2d_convnext_tiny_scratch", runs_root / "v1_2d_convnext_tiny_scratch"),
            ("v1_2d_convnext_tiny_imagenet", runs_root / "v1_2d_convnext_tiny_imagenet"),
            ("v1_2d_convnext_tiny_audioset", runs_root / "v1_2d_convnext_tiny_audioset"),
            ("v1_2d_convnext_tiny_doppler_ssl", runs_root / "v1_2d_convnext_tiny_doppler_ssl"),
            ("v1_1d_waveform_scratch", runs_root / "v1_1d_waveform_scratch"),
            ("v1_1d_waveform_doppler_ssl", runs_root / "v1_1d_waveform_doppler_ssl"),
        ]
    else:
        candidates = [
            ("logreg_dsp", runs_root / "family1_dsp" / "logreg_dsp"),
            ("xgboost_dsp", runs_root / "family1_dsp" / "xgboost_dsp"),
            ("lightgbm_dsp", runs_root / "family1_dsp" / "lightgbm_dsp"),
            ("gbdt_dsp_blend", runs_root / "family1_dsp" / "gbdt_dsp_blend"),
            ("waveform_mil", runs_root / "waveform_mil_5fold"),
            ("spec_tempogram_mil", runs_root / "spec_tempogram_mil_5fold"),
            ("spec_tempogram_seresnext", runs_root / "spec_tempogram_seresnext_5fold"),
        ]

    for name, folder in candidates:
        oof_pq = folder / "oof_predictions.parquet"
        tst_pq = folder / "test_predictions.parquet"
        if oof_pq.is_file() and tst_pq.is_file():
            oof_map[name] = pd.read_parquet(oof_pq)
            tst_map[name] = pd.read_parquet(tst_pq)
            q_pq = folder / "quarantine_predictions.parquet"
            if q_pq.is_file():
                quar_map[name] = pd.read_parquet(q_pq)
            oq = folder / "oof_quality_predictions.parquet"
            tq = folder / "test_quality_predictions.parquet"
            if oq.is_file() and tq.is_file():
                qual_map[name] = (pd.read_parquet(oq), pd.read_parquet(tq))
    return oof_map, tst_map, quar_map, qual_map


SELECTION_POLICY_VERSION = "2026-12-21"
DEFAULT_REFERENCE_MODEL = "v1_best_2d_plus_1d_logit_blend"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate standalone models and fused ensembles.")
    parser.add_argument("--suite", choices=("v0", "v1", "transfer_v2"), default="v0")
    parser.add_argument("--data-dir", type=Path, default=REPO_ROOT / "data" / "v2_curated")
    parser.add_argument("--runs-dir", type=Path, default=REPO_ROOT / "outputs" / "runs")
    parser.add_argument("--v1-baselines-dir", type=Path, default=Path("/workspace/hs2_transfer/v1_baselines"))
    parser.add_argument("--out-dir", type=Path, default=REPO_ROOT / "outputs" / "evaluation")
    parser.add_argument("--n-boot", type=int, default=1000)
    parser.add_argument("--upload-gcs", action="store_true")
    parser.add_argument("--gcs-dest", default=None)
    parser.add_argument("--gcp-project", default=DEFAULT_GCP_PROJECT)
    parser.add_argument(
        "--include-shortcut-flagged",
        action="store_true",
        help=(
            "Allow models with shortcut_review_flag=True into ensemble pools and champion "
            "selection. Use only after a human has reviewed the flag (docs/model_selection.md)."
        ),
    )
    parser.add_argument(
        "--reference-model",
        default=DEFAULT_REFERENCE_MODEL,
        help="Prior canonical champion for the paired champion-vs-reference comparison.",
    )
    parser.add_argument(
        "--allow-unproven-gains",
        action="store_true",
        help=(
            "Skip the 'clearly better' gates (ensemble vs. best member, and vs. the original "
            "--reference-model). Use only after a human review (docs/model_selection.md)."
        ),
    )
    args = parser.parse_args(argv)

    default_dest = {
        "v0": f"{CURATED_GCS_ROOT}/predictions",
        "v1": f"{CURATED_GCS_ROOT}/predictions_v1",
        "transfer_v2": f"{CURATED_GCS_ROOT}/predictions_v2_transfer",
    }[args.suite]
    gcs_dest = args.gcs_dest or default_dest
    args.out_dir.mkdir(parents=True, exist_ok=True)

    manifest_df = pd.read_parquet(args.data_dir / "manifest.parquet")
    dsp_df = pd.read_parquet(args.data_dir / "dsp_features.parquet")
    quality_by_id = dsp_df.set_index("recording_id")["quality_r_peak_mean"].to_dict()
    uri_by_id = manifest_df.set_index("recording_id")["primary_raw_gcs_uri"].to_dict()
    home_by_id = build_home_folder_lookup(manifest_df)

    oof_all, tst_all, quar_all, qual_all = _discover_model_runs(
        args.runs_dir, suite=args.suite, v1_baselines_dir=args.v1_baselines_dir
    )
    if not oof_all:
        raise RuntimeError(f"No completed {args.suite} model runs discovered under {args.runs_dir}")
    print(f"[eval] Discovered standalone {args.suite} models: {list(oof_all.keys())}", flush=True)

    shortcut_reports: dict[str, Any] = {
        m: compute_shortcut_audit(oof_all[m], tst_all[m], home_by_id, n_boot=args.n_boot)
        for m in oof_all
    }

    def _selectable(k: str) -> bool:
        if args.include_shortcut_flagged:
            return True
        return not shortcut_reports.get(k, {}).get("shortcut_review_flag", False)

    ensembles = {}
    quar_blend = None  # v0 fusion_3family_logit_blend quarantine predictions
    # Each in-run ensemble's own quarantine predictions (never shared across ensembles).
    ens_quar: dict[str, pd.DataFrame | None] = {}
    primary_keys: list[str] = []

    if args.suite == "transfer_v2":
        safe_keys = [
            k
            for k in oof_all
            if k != "v1_best_2d_plus_1d_logit_blend" and _selectable(k)
        ]
        fam_2d = [
            k
            for k in safe_keys
            if ("_2d_" in k or k.startswith("v1_2d_"))
        ]
        fam_1d = [
            k
            for k in safe_keys
            if ("_1d_" in k or k.startswith("v1_1d_"))
        ]
        fam_p4 = [k for k in safe_keys if k.startswith("p4_")]
        fam_p5 = [k for k in safe_keys if k.startswith("p5_")]

        best_2d = max(fam_2d, key=lambda k: oof_composite(oof_all[k])) if fam_2d else None
        best_1d = max(fam_1d, key=lambda k: oof_composite(oof_all[k])) if fam_1d else None
        best_p4 = max(fam_p4, key=lambda k: oof_composite(oof_all[k])) if fam_p4 else None
        best_p5 = max(fam_p5, key=lambda k: oof_composite(oof_all[k])) if fam_p5 else None
        primary_keys = [k for k in (best_2d, best_1d, best_p4, best_p5) if k is not None]

        if best_2d and best_1d:
            b2, q2 = fit_nested_simplex_logit_blend(
                {best_2d: oof_all[best_2d], best_1d: oof_all[best_1d]},
                {best_2d: tst_all[best_2d], best_1d: tst_all[best_1d]},
                ensemble_name="v2_best_2d_plus_1d_logit_blend",
                quarantine_tables=quar_all,
            )
            ensembles[b2.name] = b2
            ens_quar[b2.name] = q2

        if best_2d and best_1d and best_p4:
            b3, q3 = fit_nested_simplex_logit_blend(
                {k: oof_all[k] for k in (best_2d, best_1d, best_p4)},
                {k: tst_all[k] for k in (best_2d, best_1d, best_p4)},
                ensemble_name="v2_3family_2d_1d_vit_blend",
                quarantine_tables=quar_all,
            )
            ensembles[b3.name] = b3
            ens_quar[b3.name] = q3

        if len(primary_keys) >= 3:
            b_multi, q_multi = fit_nested_simplex_logit_blend(
                {k: oof_all[k] for k in primary_keys},
                {k: tst_all[k] for k in primary_keys},
                ensemble_name="v2_multifamily_logit_blend",
                quarantine_tables=quar_all,
            )
            s_multi = fit_nested_stacker(
                {k: oof_all[k] for k in primary_keys},
                {k: tst_all[k] for k in primary_keys},
                ensemble_name="v2_multifamily_stacker",
            )
            ensembles[b_multi.name] = b_multi
            ensembles[s_multi.name] = s_multi
            ens_quar[b_multi.name] = q_multi

        # Also fit top-6 OOF shortcut-safe transfer models blend
        top_safe = sorted(
            [k for k in safe_keys if not k.startswith("v1_")],
            key=lambda k: oof_composite(oof_all[k]),
            reverse=True,
        )[:6]
        if len(top_safe) >= 3:
            b_top, q_top = fit_nested_simplex_logit_blend(
                {k: oof_all[k] for k in top_safe},
                {k: tst_all[k] for k in top_safe},
                ensemble_name="v2_top_transfer_logit_blend",
                quarantine_tables=quar_all,
            )
            ensembles[b_top.name] = b_top
            ens_quar[b_top.name] = q_top
    elif args.suite == "v1":
        v1_2d_keys = [k for k in oof_all if k.startswith("v1_2d_") and _selectable(k)]
        v1_1d_keys = [k for k in oof_all if k.startswith("v1_1d_") and _selectable(k)]
        primary_keys = list(oof_all.keys())
        best_2d = max(v1_2d_keys, key=lambda k: oof_composite(oof_all[k])) if v1_2d_keys else None
        best_1d = max(v1_1d_keys, key=lambda k: oof_composite(oof_all[k])) if v1_1d_keys else None
        if best_2d and best_1d:
            n_blend, n_quar = fit_nested_simplex_logit_blend(
                {best_2d: oof_all[best_2d], best_1d: oof_all[best_1d]},
                {best_2d: tst_all[best_2d], best_1d: tst_all[best_1d]},
                ensemble_name="v1_best_2d_plus_1d_logit_blend",
                quarantine_tables=quar_all,
            )
            n_stack = fit_nested_stacker(
                {best_2d: oof_all[best_2d], best_1d: oof_all[best_1d]},
                {best_2d: tst_all[best_2d], best_1d: tst_all[best_1d]},
                ensemble_name="v1_best_2d_plus_1d_stacker",
            )
            ensembles[n_blend.name] = n_blend
            ens_quar[n_blend.name] = n_quar
            ensembles[n_stack.name] = n_stack
    else:
        primary_keys = [
            k
            for k in (
                "gbdt_dsp_blend",
                "waveform_mil",
                "spec_tempogram_mil",
                "spec_tempogram_seresnext",
            )
            if k in oof_all
        ]
        primary_oof = {k: oof_all[k] for k in primary_keys}
        primary_tst = {k: tst_all[k] for k in primary_keys}

        ensembles, quar_blend = build_all_ensembles_and_ablations(
            primary_oof, primary_tst, quarantine_tables=quar_all
        )
        neural_keys = [
            k
            for k in ("waveform_mil", "spec_tempogram_mil", "spec_tempogram_seresnext")
            if k in oof_all
        ]
        if len(neural_keys) >= 2:
            n_blend, n_quar = fit_nested_simplex_logit_blend(
                {k: oof_all[k] for k in neural_keys},
                {k: tst_all[k] for k in neural_keys},
                ensemble_name="neural_2family_logit_blend",
                quarantine_tables=quar_all,
            )
            n_stack = fit_nested_stacker(
                {k: oof_all[k] for k in neural_keys},
                {k: tst_all[k] for k in neural_keys},
                ensemble_name="neural_2family_stacker",
            )
            ensembles[n_blend.name] = n_blend
            ens_quar[n_blend.name] = n_quar
            ensembles[n_stack.name] = n_stack

    for ens_name, ens_out in ensembles.items():
        oof_all[ens_name] = ens_out.oof_df
        tst_all[ens_name] = ens_out.test_df
        shortcut_reports[ens_name] = compute_shortcut_audit(
            ens_out.oof_df, ens_out.test_df, home_by_id, n_boot=args.n_boot
        )

    # Build optional blended neural+DSP quality signal if P2/P3/Combo exported quality predictions
    neural_q_oof_by_id: dict[str, float] = {}
    neural_q_tst_by_id: dict[str, float] = {}
    if qual_all:
        oq_mats = [
            q_o.set_index("recording_id")["pred_quality"] for q_o, _ in qual_all.values()
        ]
        tq_mats = [
            q_t.set_index("recording_id")["pred_quality"] for _, q_t in qual_all.values()
        ]
        neural_q_oof_by_id = pd.concat(oq_mats, axis=1).mean(axis=1).to_dict()
        neural_q_tst_by_id = pd.concat(tq_mats, axis=1).mean(axis=1).to_dict()

    eval1_reports: dict[str, Any] = {}
    eval2_reports: dict[str, Any] = {}
    eval2_neural_qual_reports: dict[str, Any] = {}
    triage_oof_cols: dict[str, np.ndarray] = {}
    triage_tst_cols: dict[str, np.ndarray] = {}

    for m_name in oof_all:
        odf = oof_all[m_name].sort_values("recording_id").reset_index(drop=True)
        tdf = tst_all[m_name].sort_values("recording_id").reset_index(drop=True)
        oof_all[m_name] = odf
        tst_all[m_name] = tdf

        ev1 = evaluate_binary_suite(odf, tdf, n_boot=args.n_boot)
        eval1_reports[m_name] = ev1

        center_th = ev1["oof_operating_points"]["max_youden_j"]["threshold"]
        q_oof = odf["recording_id"].map(quality_by_id).to_numpy(dtype=float)
        q_tst = tdf["recording_id"].map(quality_by_id).to_numpy(dtype=float)

        if m_name in ens_quar:
            q_df = ens_quar[m_name]
        elif m_name == "fusion_3family_logit_blend":
            q_df = quar_blend
        else:
            # Standalone runs (and archived v1 baselines, which ship no quarantine table).
            q_df = quar_all.get(m_name)
        q_qual = (
            q_df["recording_id"].map(quality_by_id).to_numpy(dtype=float)
            if q_df is not None
            else None
        )
        ev2, st_oof, st_tst = evaluate_triage_suite(
            odf,
            tdf,
            center_threshold=center_th,
            oof_quality=q_oof,
            test_quality=q_tst,
            quarantine_df=q_df,
            quarantine_quality=q_qual,
        )
        eval2_reports[m_name] = ev2
        triage_oof_cols[m_name] = st_oof
        triage_tst_cols[m_name] = st_tst

        if neural_q_oof_by_id and neural_q_tst_by_id:
            nq_oof = 0.5 * q_oof + 0.5 * odf["recording_id"].map(neural_q_oof_by_id).fillna(0.5).to_numpy(dtype=float)
            nq_tst = 0.5 * q_tst + 0.5 * tdf["recording_id"].map(neural_q_tst_by_id).fillna(0.5).to_numpy(dtype=float)
            ev2_nq, _, _ = evaluate_triage_suite(
                odf,
                tdf,
                center_threshold=center_th,
                oof_quality=nq_oof,
                test_quality=nq_tst,
                quarantine_df=q_df,
                quarantine_quality=q_qual,
            )
            eval2_neural_qual_reports[m_name] = ev2_nq

    composite_by_model = {k: oof_composite(oof_all[k]) for k in eval1_reports}

    reference = args.reference_model if args.reference_model in oof_all else None

    def _paired(model: str, baseline: str) -> dict[str, Any]:
        return {
            "baseline": baseline,
            **paired_cluster_bootstrap_delta(oof_all[model], oof_all[baseline], n_boot=args.n_boot),
        }

    def _clear(cmp: dict[str, Any]) -> bool:
        return bool(cmp["delta_composite"]["p2_5"] > 0)

    # Ensemble lift (docs/model_selection.md, Rule 3). "Clearly better" = the paired
    # patient-cluster bootstrap 95% CI of the OOF composite delta lies entirely above 0.
    # Gate: each ensemble must clearly beat its best single member. Diagnostic only: the
    # step-by-step lift over every smaller ensemble it contains.
    ensemble_lift: dict[str, Any] = {}
    for ens_name, ens_out in ensembles.items():
        members = set(ens_out.member_names)
        entry: dict[str, Any] = {"members": list(ens_out.member_names)}
        member_keys = [m for m in ens_out.member_names if m in oof_all]
        if member_keys:
            best_member = max(member_keys, key=lambda m: composite_by_model[m])
            entry["vs_best_member"] = _paired(ens_name, best_member)
            entry["clearly_beats_best_member"] = _clear(entry["vs_best_member"])
        else:
            entry["clearly_beats_best_member"] = True
        nested = sorted(o for o, o_out in ensembles.items() if set(o_out.member_names) < members)
        entry["vs_nested_sub_ensembles"] = {sub: _paired(ens_name, sub) for sub in nested}
        entry["nested_steps_all_clear"] = all(
            _clear(c) for c in entry["vs_nested_sub_ensembles"].values()
        )
        ensemble_lift[ens_name] = entry

    # Rule 4: the "best" system must clearly beat the original (prior canonical champion).
    # Models whose OOF composite point estimate is not above the original's cannot clear the
    # bar and are not bootstrapped.
    vs_original: dict[str, Any] = {}
    if reference is not None:
        for k in eval1_reports:
            if k == reference or not _selectable(k):
                continue
            if composite_by_model[k] > composite_by_model[reference]:
                vs_original[k] = _paired(k, reference)

    def _exclusion_reasons(k: str) -> list[str]:
        reasons: list[str] = []
        if not _selectable(k):
            reasons += [f"shortcut_review_flag: {r}" for r in shortcut_reports[k]["flag_reasons"]]
            return reasons
        if args.allow_unproven_gains:
            return reasons
        lift = ensemble_lift.get(k)
        if lift is not None and not lift["clearly_beats_best_member"]:
            lo = lift["vs_best_member"]["delta_composite"]["p2_5"]
            reasons.append(
                f"ensemble_lift: vs best member {lift['vs_best_member']['baseline']}: "
                f"delta_composite CI lower {lo:+.4f} <= 0"
            )
        if reference is not None and k != reference:
            cmp = vs_original.get(k)
            if cmp is None:
                reasons.append(f"vs_original: OOF composite not above {reference}")
            elif not _clear(cmp):
                lo = cmp["delta_composite"]["p2_5"]
                reasons.append(
                    f"vs_original: delta_composite vs {reference} CI lower {lo:+.4f} <= 0"
                )
        return reasons

    excluded_from_selection = {
        k: r for k in eval1_reports if (r := _exclusion_reasons(k))
    }

    def _eligible(k: str) -> bool:
        return k not in excluded_from_selection

    # Champion ("best" system) = max pooled OOF composite among eligible models. If nothing
    # clearly beats the original, the original stays champion.
    elig_champs = [k for k in eval1_reports if _eligible(k)] or list(eval1_reports.keys())
    champion = max(elig_champs, key=lambda k: composite_by_model[k])
    print(f"[eval] Selected OOF champion (best) model: {champion}", flush=True)
    if excluded_from_selection:
        print(f"[eval] Excluded from selection: {sorted(excluded_from_selection)}", flush=True)

    # Leaderboard sorted strictly by OOF composite; Test columns are audit-only.
    leaderboard: list[dict[str, Any]] = []
    for k in sorted(eval1_reports, key=lambda m: composite_by_model[m], reverse=True):
        ev1 = eval1_reports[k]
        aud = shortcut_reports.get(k, {})
        test_ci = ev1["test_95pct_cluster_bootstrap_ci_at_max_youden_j"]
        leaderboard.append(
            {
                "rank_by_oof_composite": len(leaderboard) + 1,
                "model": k,
                "is_ensemble": k in ensembles,
                "selectable": _selectable(k),
                "eligible_for_champion": _eligible(k),
                "vs_original": vs_original.get(k),
                "oof_composite": round(composite_by_model[k], 5),
                "oof_roc_auc": ev1["oof_global"]["roc_auc"],
                "oof_pr_auc": ev1["oof_global"]["pr_auc"],
                "oof_brier": ev1["oof_global"]["brier"],
                "oof_log_loss": ev1["oof_global"]["log_loss"],
                "fold_stability": per_fold_oof_summary(oof_all[k]),
                "pair_weighted_within_fold_gap": aud.get("pair_weighted_within_fold_gap"),
                "dominant_home_fold_gap": aud.get("dominant_home_fold_gap"),
                "shortcut_review_flag": aud.get("shortcut_review_flag"),
                "test_roc_auc_audit_only": ev1["test_global"]["roc_auc"],
                "test_roc_auc_95pct_ci": test_ci["roc_auc"],
                "test_pr_auc_audit_only": ev1["test_global"]["pr_auc"],
                "test_pr_auc_95pct_ci": test_ci["pr_auc"],
            }
        )

    champion_vs_reference: dict[str, Any] | None = None
    if reference is not None and reference != champion:
        champion_vs_reference = {
            "champion": champion,
            "reference": reference,
            "oof": paired_cluster_bootstrap_delta(
                oof_all[champion], oof_all[reference], n_boot=args.n_boot
            ),
            "test_audit_only": paired_cluster_bootstrap_delta(
                tst_all[champion], tst_all[reference], n_boot=args.n_boot
            ),
        }

    full_report = {
        "suite": args.suite,
        "selection_policy_version": SELECTION_POLICY_VERSION,
        "champion_model_by_oof": champion,
        "include_shortcut_flagged": bool(args.include_shortcut_flagged),
        "allow_unproven_gains": bool(args.allow_unproven_gains),
        "reported_systems": {"original": reference, "best": champion},
        "excluded_from_selection": excluded_from_selection,
        "model_selection_leaderboard": leaderboard,
        "ensemble_marginal_lift": {
            "n_ensemble_candidates_screened": len(ensembles),
            "ensembles": ensemble_lift,
        },
        "champion_vs_reference": champion_vs_reference,
        "ensemble_weights": {k: v.weights for k, v in ensembles.items()},
        "recording_source_shortcut_audit": shortcut_reports,
        "evaluation_1_binary_100pct_coverage": eval1_reports,
        "evaluation_2_clinical_3state_triage": eval2_reports,
        "evaluation_2_with_learned_neural_quality": eval2_neural_qual_reports,
    }
    (args.out_dir / "evaluation_report.json").write_text(
        json.dumps(full_report, indent=2) + "\n", encoding="utf-8"
    )

    for split_tag, table_dict, triage_dict in (
        ("oof", oof_all, triage_oof_cols),
        ("test", tst_all, triage_tst_cols),
    ):
        ref = table_dict[champion].copy()
        master = pd.DataFrame(
            {
                "recording_id": ref["recording_id"],
                "primary_raw_gcs_uri": ref["recording_id"].map(uri_by_id),
                "split": ref["split"],
                "patient_group": ref["patient_group"],
                "y_true": ref["y_true"],
                "curated_subtype": ref["curated_subtype"],
                "dsp_quality_r_peak": ref["recording_id"].map(quality_by_id).round(5),
            }
        )
        for m_name, m_df in table_dict.items():
            master[f"prob_{m_name}"] = m_df["y_prob"].round(6)
        champ_th = eval1_reports[champion]["oof_operating_points"]["max_youden_j"]["threshold"]
        master["champion_binary_pred_max_youden_j"] = (
            master[f"prob_{champion}"] >= champ_th
        ).astype(int)
        master["champion_triage_10pct_yellow"] = triage_dict[champion]

        master.to_csv(args.out_dir / f"{split_tag}_predictions.csv", index=False)
        master.to_parquet(args.out_dir / f"{split_tag}_predictions.parquet", index=False)

    plot_candidates = [
        *primary_keys,
        "v1_best_2d_plus_1d_logit_blend",
        "v2_best_2d_plus_1d_logit_blend",
        "v2_multifamily_logit_blend",
        "v2_top_transfer_logit_blend",
        "neural_2family_logit_blend",
        champion,
    ]
    seen_pk: list[str] = []
    for k in plot_candidates:
        if k in tst_all and k not in seen_pk:
            seen_pk.append(k)

    plot_roc_and_pr_frontiers(
        {k: tst_all[k] for k in seen_pk}, args.out_dir / "eval1_roc_pr_frontiers.png"
    )
    plot_triage_coverage_tradeoff(
        eval2_reports[champion], champion, args.out_dir / "eval2_triage_coverage_tradeoff.png"
    )
    champ_th = eval1_reports[champion]["oof_operating_points"]["max_youden_j"]["threshold"]
    plot_confusion_and_subtypes(
        tst_all[champion],
        champ_th,
        champion,
        args.out_dir / "eval1_champion_confusion_and_subtypes.png",
    )

    if args.upload_gcs:
        uploaded = upload_directory_to_gcs(args.out_dir, gcs_dest, project=args.gcp_project)
        print(f"[eval] Uploaded {len(uploaded)} evaluation files to {gcs_dest}", flush=True)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
