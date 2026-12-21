"""Home-folder provenance audit (human-review warning, not an automated quality gate).

Compares how well a model separates normals from abnormals whose waveform also exists in a
home patient folder (`/normal/normals-20241116/<subject>/...`) vs. all other abnormals.

Why it is built this way (see `docs/model_selection.md` for the full rationale):

* **Provenance uses every duplicate URI.** `primary_raw_gcs_uri` is `sorted(uris)[0]`
  (`curate.py`), so a home recording copied into `abnormal/` for review gets an `abnormal/`
  primary URI purely because `'a' < 'n'`. A positive counts as "home" iff *any* of its
  `all_duplicate_raw_gcs_uris` contains `/normal/`.
* **`abnormal/` is not clinical hardware.** Nearly all recordings are home handheld Doppler +
  smartphone, so the non-home stratum is called `other_abn`, not "clinical".
* **The decision statistic is within-fold.** Pooled OOF gaps mix in cross-fold calibration
  drift (each fold is scored by a different checkpoint). The pair-weighted within-fold gap
  `sum_k n_home_k * n_neg_k * gap_k / sum_k n_home_k * n_neg_k` compares strata scored by the
  same checkpoint, and weights tiny folds (e.g. `n_home = 3`) appropriately.
* **The audit is underpowered.** On the v2 curated split ~47% of OOF home positives come from a
  single subject (sustained ~180 BPM tachycardia) concentrated in one fold, so cluster-bootstrap
  CIs on the gap span ~0.3 AUC and their lower bounds sit below 0 even for known-bad models.
  The flag therefore uses point estimates and is a prompt for human review.
"""

from __future__ import annotations

import json
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

HOME_FOLDER_DEFINITION = "any_duplicate_raw_gcs_uri_contains_/normal/"
HOME_FOLDER_TOKEN = "/normal/"

# Tuned on the 3 known cases available at policy time (v1 ImageNet +0.148 / AudioSet +0.107 /
# p5 PaPaGei +0.118 pair-weighted; every other v1 + transfer_v2 run was <= +0.025, and <= +0.041
# on the dominant home fold). Treat as a review trigger, not a calibrated significance test.
SHORTCUT_REVIEW_GAP_THRESHOLD = 0.10


def _parse_uri_list(raw: Any) -> list[str]:
    if raw is None or (isinstance(raw, float) and np.isnan(raw)):
        return []
    if isinstance(raw, (list, tuple, np.ndarray)):
        return [str(u) for u in raw]
    text = str(raw)
    try:
        parsed = json.loads(text)
    except (json.JSONDecodeError, TypeError):
        return [text]
    if isinstance(parsed, list):
        return [str(u) for u in parsed]
    return [str(parsed)]


def is_home_folder_uri_list(uris: list[str]) -> bool:
    """True iff any URI lives under a `/normal/` folder (never matches `/abnormal/`)."""
    return any(HOME_FOLDER_TOKEN in u.lower() for u in uris)


def build_home_folder_lookup(manifest_df: pd.DataFrame) -> dict[str, bool]:
    """Map `recording_id -> bool` home-folder provenance from the curated manifest."""
    if "all_duplicate_raw_gcs_uris" in manifest_df.columns:
        col = manifest_df["all_duplicate_raw_gcs_uris"]
    else:  # pragma: no cover - legacy manifests without duplicate tracking
        col = manifest_df["primary_raw_gcs_uri"].map(lambda u: [u])
    return {
        str(rid): is_home_folder_uri_list(_parse_uri_list(raw))
        for rid, raw in zip(manifest_df["recording_id"], col, strict=True)
    }


def _stratum_gap(
    y: np.ndarray, p: np.ndarray, home_pos: np.ndarray
) -> tuple[float, float, float]:
    """Return `(home_roc, other_roc, other_minus_home_gap)`; NaN when a stratum is empty."""
    neg = y == 0
    other_pos = (y == 1) & ~home_pos
    if not neg.any() or not home_pos.any() or not other_pos.any():
        return float("nan"), float("nan"), float("nan")
    hm = neg | home_pos
    om = neg | other_pos
    home_roc = float(roc_auc_score(y[hm], p[hm]))
    other_roc = float(roc_auc_score(y[om], p[om]))
    return home_roc, other_roc, other_roc - home_roc


def _r(x: float) -> float | None:
    return None if x is None or not np.isfinite(x) else round(float(x), 5)


def _arrays(df: pd.DataFrame, home_by_id: dict[str, bool]) -> tuple[np.ndarray, ...]:
    y = df["y_true"].to_numpy(dtype=np.int32)
    p = df["y_prob"].to_numpy(dtype=np.float64)
    home = df["recording_id"].astype(str).map(home_by_id).fillna(False).to_numpy(dtype=bool)
    home_pos = (y == 1) & home  # explicit parentheses: `&` binds tighter than comparisons
    return y, p, home_pos


def _pooled(df: pd.DataFrame, home_by_id: dict[str, bool], prefix: str) -> dict[str, Any]:
    y, p, home_pos = _arrays(df, home_by_id)
    h, o, g = _stratum_gap(y, p, home_pos)
    return {
        f"{prefix}_home_abn_roc_auc": _r(h),
        f"{prefix}_other_abn_roc_auc": _r(o),
        f"{prefix}_pooled_gap": _r(g),
        f"n_{prefix}_home_abn": int(home_pos.sum()),
        f"n_{prefix}_other_abn": int(((y == 1) & ~home_pos).sum()),
    }


def _bootstrap_pooled_gap_ci(
    df: pd.DataFrame, home_by_id: dict[str, bool], *, n_boot: int, seed: int
) -> dict[str, Any]:
    y, p, home_pos = _arrays(df, home_by_id)
    groups = df["patient_group"].astype(str).to_numpy()
    uniq, inv = np.unique(groups, return_inverse=True)
    members = [np.flatnonzero(inv == i) for i in range(len(uniq))]
    rng = np.random.default_rng(seed)
    gaps: list[float] = []
    for _ in range(n_boot):
        pick = rng.integers(0, len(uniq), size=len(uniq))
        idx = np.concatenate([members[i] for i in pick])
        g = _stratum_gap(y[idx], p[idx], home_pos[idx])[2]
        if np.isfinite(g):
            gaps.append(g)
    if not gaps:
        return {"p2_5": None, "p97_5": None, "n_valid_resamples": 0}
    lo, hi = np.percentile(gaps, [2.5, 97.5])
    return {"p2_5": _r(lo), "p97_5": _r(hi), "n_valid_resamples": len(gaps)}


def compute_shortcut_audit(
    oof_df: pd.DataFrame,
    test_df: pd.DataFrame,
    home_by_id: dict[str, bool],
    *,
    n_boot: int = 1000,
    seed: int = 42,
    threshold: float = SHORTCUT_REVIEW_GAP_THRESHOLD,
) -> dict[str, Any]:
    """Compute pooled + within-fold home-folder gaps and the human-review flag for one model."""
    out: dict[str, Any] = {"definition": HOME_FOLDER_DEFINITION, "threshold": threshold}
    out.update(_pooled(oof_df, home_by_id, "oof"))
    out["oof_pooled_gap_95pct_cluster_ci"] = _bootstrap_pooled_gap_ci(
        oof_df, home_by_id, n_boot=n_boot, seed=seed
    )

    per_fold: dict[str, dict[str, Any]] = {}
    num = den = 0.0
    for fold, g in oof_df.groupby("split", sort=True):
        y, p, home_pos = _arrays(g, home_by_id)
        _, _, gap = _stratum_gap(y, p, home_pos)
        n_home = int(home_pos.sum())
        n_neg = int((y == 0).sum())
        per_fold[str(fold)] = {
            "gap": _r(gap),
            "n_home_abn": n_home,
            "n_other_abn": int(((y == 1) & ~home_pos).sum()),
        }
        if np.isfinite(gap):
            w = float(n_home * n_neg)
            num += w * gap
            den += w
    pw_gap = num / den if den > 0 else float("nan")
    out["per_fold"] = per_fold
    out["pair_weighted_within_fold_gap"] = _r(pw_gap)

    valid = {k: v for k, v in per_fold.items() if v["gap"] is not None}
    if valid:
        dom = max(sorted(valid), key=lambda k: valid[k]["n_home_abn"])
        out["dominant_home_fold"] = dom
        out["dominant_home_fold_gap"] = valid[dom]["gap"]
    else:
        out["dominant_home_fold"] = None
        out["dominant_home_fold_gap"] = None

    y, _, home_pos = _arrays(oof_df, home_by_id)
    home_groups = oof_df.loc[home_pos, "patient_group"].astype(str).value_counts()
    out["n_home_patient_groups"] = int(home_groups.size)
    out["top_home_patient_group"] = str(home_groups.index[0]) if home_groups.size else None
    out["top_home_group_share"] = (
        _r(float(home_groups.iloc[0]) / float(home_groups.sum())) if home_groups.size else None
    )

    out.update(_pooled(test_df, home_by_id, "test"))

    reasons: list[str] = []
    if out["pair_weighted_within_fold_gap"] is not None and pw_gap > threshold:
        reasons.append(f"pair_weighted_within_fold_gap {pw_gap:+.3f} > {threshold}")
    dom_gap = out["dominant_home_fold_gap"]
    if dom_gap is not None and dom_gap > threshold:
        reasons.append(f"dominant_home_fold ({out['dominant_home_fold']}) gap {dom_gap:+.3f} > {threshold}")
    out["shortcut_review_flag"] = bool(reasons)
    out["flag_reasons"] = reasons
    out["shortcut_safe"] = not reasons  # deprecated alias kept for older report readers
    return out
