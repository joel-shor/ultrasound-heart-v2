"""Tests for the home-folder provenance audit and paired cluster-bootstrap deltas."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from heartsounds.eval.metrics import paired_cluster_bootstrap_delta, per_fold_oof_summary
from heartsounds.eval.shortcut_audit import (
    build_home_folder_lookup,
    compute_shortcut_audit,
)


def test_home_lookup_uses_all_duplicates_and_never_matches_abnormal() -> None:
    manifest = pd.DataFrame(
        {
            "recording_id": ["home_only", "abn_only", "both"],
            "primary_raw_gcs_uri": [
                "gs://b/normal/normals-20241116/s1/a.m4a",
                "gs://b/abnormal/20241120/x.m4a",
                "gs://b/abnormal/20241120/Sent to Joel/y.m4a",  # sorted() picks abnormal/ first
            ],
            "all_duplicate_raw_gcs_uris": [
                json.dumps(["gs://b/normal/normals-20241116/s1/a.m4a"]),
                json.dumps(["gs://b/abnormal/20241120/x.m4a"]),
                json.dumps(
                    [
                        "gs://b/abnormal/20241120/Sent to Joel/y.m4a",
                        "gs://b/normal/normals-20241116/s2/y.m4a",
                    ]
                ),
            ],
        }
    )
    lookup = build_home_folder_lookup(manifest)
    assert lookup == {"home_only": True, "abn_only": False, "both": True}


def test_normals_never_counted_as_home_abnormals() -> None:
    """Regression for `(y == 1) & find(...) >= 0` precedence bug (mask was all-True)."""
    df = pd.DataFrame(
        {
            "recording_id": [f"r{i}" for i in range(6)],
            "split": ["fold_0"] * 6,
            "patient_group": [f"g{i}" for i in range(6)],
            "y_true": [0, 0, 0, 1, 1, 1],
            "y_prob": [0.1, 0.2, 0.3, 0.9, 0.8, 0.7],
        }
    )
    home = {"r0": True, "r1": True, "r2": True, "r3": True, "r4": False, "r5": False}
    aud = compute_shortcut_audit(df, df, home, n_boot=10)
    assert aud["n_oof_home_abn"] == 1
    assert aud["n_oof_other_abn"] == 2


def _synthetic_oof(
    *,
    seed: int,
    home_penalty: float,
    fold_shift: dict[str, float] | None = None,
    n_home_by_fold: dict[str, int] | None = None,
) -> tuple[pd.DataFrame, dict[str, bool]]:
    """5 folds x (200 neg + 20 other abn + n_home home abn); optional per-fold logit shift."""
    rng = np.random.default_rng(seed)
    n_home_by_fold = n_home_by_fold or {f"fold_{k}": 10 for k in range(5)}
    fold_shift = fold_shift or {}
    rows: list[dict] = []
    home: dict[str, bool] = {}
    for k in range(5):
        fold = f"fold_{k}"
        shift = fold_shift.get(fold, 0.0)
        specs = [(0, False, 200), (1, False, 20), (1, True, n_home_by_fold.get(fold, 0))]
        for y, is_home, n in specs:
            for i in range(n):
                rid = f"{fold}_{y}_{int(is_home)}_{i}"
                mu = -3.0 if y == 0 else (3.0 - (home_penalty if is_home else 0.0))
                rows.append(
                    {
                        "recording_id": rid,
                        "split": fold,
                        "patient_group": f"{fold}_g{i % 25}_{y}{int(is_home)}",
                        "y_true": y,
                        "y_prob": float(1 / (1 + np.exp(-(mu + shift + rng.normal(0, 1.5))))),
                    }
                )
                home[rid] = is_home
    return pd.DataFrame(rows), home


def test_flag_fires_when_home_abnormals_scored_low_within_fold() -> None:
    oof, home = _synthetic_oof(seed=0, home_penalty=4.0)
    aud = compute_shortcut_audit(oof, oof, home, n_boot=50)
    assert aud["pair_weighted_within_fold_gap"] > 0.10
    assert aud["shortcut_review_flag"] is True
    assert aud["flag_reasons"]


def test_cross_fold_drift_inflates_pooled_gap_but_not_within_fold_gap() -> None:
    """All home positives in fold_1, whose checkpoint scores everything 6 logits lower."""
    oof, home = _synthetic_oof(
        seed=1,
        home_penalty=0.0,
        fold_shift={"fold_1": -6.0},
        n_home_by_fold={"fold_1": 40},
    )
    aud = compute_shortcut_audit(oof, oof, home, n_boot=50)
    assert aud["oof_pooled_gap"] > 0.10
    assert abs(aud["pair_weighted_within_fold_gap"]) < 0.05
    assert aud["dominant_home_fold"] == "fold_1"
    assert aud["shortcut_review_flag"] is False

    stab = per_fold_oof_summary(oof)
    assert stab["pooled_minus_mean_fold_roc"] < -0.01


def test_tiny_fold_with_extreme_gap_does_not_trigger_flag() -> None:
    oof, home = _synthetic_oof(
        seed=2,
        home_penalty=0.0,
        n_home_by_fold={"fold_0": 40, "fold_2": 3},
    )
    # Destroy the 3 home positives in fold_2 only.
    tiny = oof["recording_id"].str.startswith("fold_2_1_1_")
    oof.loc[tiny, "y_prob"] = 1e-4
    aud = compute_shortcut_audit(oof, oof, home, n_boot=50)
    assert aud["per_fold"]["fold_2"]["gap"] > 0.5
    assert aud["dominant_home_fold"] == "fold_0"
    assert aud["pair_weighted_within_fold_gap"] < 0.10
    assert aud["shortcut_review_flag"] is False


def test_paired_cluster_bootstrap_delta() -> None:
    oof, _ = _synthetic_oof(seed=3, home_penalty=0.0)
    same = paired_cluster_bootstrap_delta(oof, oof, n_boot=50)
    assert same["delta_roc_auc"]["point"] == 0.0
    assert same["delta_composite"]["p2_5"] == 0.0 and same["delta_composite"]["p97_5"] == 0.0

    rng = np.random.default_rng(0)
    worse = oof.copy()
    logits = np.log(worse["y_prob"] / (1 - worse["y_prob"])) + rng.normal(0, 3.0, len(worse))
    worse["y_prob"] = 1 / (1 + np.exp(-logits))
    better = paired_cluster_bootstrap_delta(oof, worse, n_boot=200)
    assert better["delta_roc_auc"]["point"] > 0
    assert better["delta_roc_auc"]["p2_5"] > 0
    assert better["delta_composite"]["p_delta_gt_0"] > 0.97
