# Experiment Results Index (`ultrasound-heart-v2`)

This directory is the **canonical source of truth** for validated model performance, experiment writeups, and diagnostic figures in `ultrasound-heart-v2`.

> **Current Canonical Best Published System (`v1_20261123_2dfix`):**
> **`v1_best_2d_plus_1d_logit_blend`** (`54%` 2D `ConvNeXt-Tiny` `doppler_ssl` + `46%` 1D `WaveformMILNet` `doppler_ssl`)
> - **OOF (`n = 6,009`, `301` patient groups):** `0.9773` ROC-AUC / `0.8467` PR-AUC (`0.9741` Home-Abn vs. `0.9777` Clinical-Abn ROC-AUC; `+0.0036` shortcut gap)
> - **Held-Out Test (`n = 996`, `46` disjoint patient groups):** `0.9664` ROC-AUC / `0.8115` PR-AUC (`88.5%` Sens / `95.1%` Spec at OOF `max_youden_j`)
> - **Evaluation 2 (3-State Triage at `12.4%` Test Yellow rate):** `97.8%` definitive sensitivity / `97.3%` definitive specificity (`98.1%` Red+Yellow actionable rate; `2/2` quarantined `NON_DIAGNOSTIC` routed to `YELLOW_RERECORD`)
> - **Full Writeup:** [`v1_20261123_2dfix.md`](./v1_20261123_2dfix.md)

> **Note on Manuscript Draft (`paper/`):** [`paper/Frontiers in medicine paper.docx`](../paper/Frontiers%20in%20medicine%20paper.docx) is an early draft whose Methods/Results sections still contain superseded prototype metrics. Always treat this `results/` directory and its linked GCS archives as authoritative.

---

## Experiment Index

| Version | Date | Status | Champion Model (Selected by OOF) | OOF ROC / PR (`n = 6,009`) | Test ROC / PR (`n = 996`) | Eval 2 Def. Sens / Spec (Yellow Rate) | Writeup & Figures | GCS Predictions Archive |
| :--- | :---: | :---: | :--- | :---: | :---: | :---: | :--- | :--- |
| **`v0`** | 2026-11-22 | Complete | `neural_2family_logit_blend` (1D scratch + 2D ConvNeXt-Small IN + 2D SE-ResNeXt-50 IN) | `0.9707 / 0.8291` | `0.9745 / 0.8583` | `97.9% / 94.8%` (`12.6%`) | [`v0_20261122_nowarmstart.md`](./v0_20261122_nowarmstart.md) · [`figures/v0_20261122_nowarmstart/`](./figures/v0_20261122_nowarmstart/) | `gs://data-processed-dualregion/v2_curated/predictions/` |
| **`v1`** | 2026-11-23 | **Complete (Canonical)** | `v1_best_2d_plus_1d_logit_blend` (2D ConvNeXt-Tiny SSL + 1D Waveform SSL) | **`0.9773 / 0.8467`** | `0.9664 / 0.8115` | **`97.8% / 97.3%`** (`12.4%`) | [`v1_20261123_2dfix.md`](./v1_20261123_2dfix.md) · [`figures/v1_20261123_2dfix/`](./figures/v1_20261123_2dfix/) | `gs://data-processed-dualregion/v2_curated/predictions_v1/` |
| **`transfer_v2`** | 2026-12-20+ | In Progress (Cedar P1–P6) | *Pending final evaluation* | *TBD* | *TBD* | *TBD* | *Will be added as `v2_YYYYMMDD_transfer.md` once Cedar wave + evaluation finish* | `gs://data-processed-dualregion/v2_curated/predictions_v2_transfer/` |

---

## Evaluation Framework Summary

All reports evaluate models on the exact same curated 4,000 Hz dataset (`gs://data-processed-dualregion/v2_curated/`: `6,009` dev recordings across `301` patient groups in 5-fold patient-grouped CV; `996` held-out test recordings across `46` disjoint patient groups; `19` quarantined recordings). All operating cutoffs, triage boundaries, and ensemble weights are fit strictly on OOF validation and applied once to the held-out test set.

1. **Evaluation 1 — 100%-Coverage Binary Classification:** Every recording is classified `Normal` (`0`) or `Abnormal` (`1`) with no abstentions. Primary metrics are ROC-AUC, PR-AUC, 95% patient-cluster bootstrap CIs (`1,000` resamples), sensitivity/specificity/Youden's $J$/balanced accuracy at OOF `max_youden_j`, `equal_sens_spec`, and `max_f1`, plus abnormal subtype recall (`PAC`, `AVB`, `ABNORMAL_GENERIC`).
2. **Evaluation 2 — 3-State Clinical Triage (`GREEN_NORMAL` / `YELLOW_RERECORD` / `RED_ABNORMAL`):** Combines decision-boundary log-odds margin with signal quality (`quality_r_peak_mean`, and optionally learned neural `pred_quality` in `transfer_v2`) to route borderline or noisy clips to `YELLOW_RERECORD` across OOF-calibrated Yellow budgets (`0%`, `5%`, `10%`, `15%`, `20%`). Reports definitive sensitivity/specificity on `Green`/`Red` calls, all-abnormal actionable rate (`Red + Yellow`), and disposition of the `19` quarantined clips.
3. **Home-Folder Shortcut Audit (Mandatory Since `v1`; redefined 2026-12-21):** Compares ROC-AUC on abnormals whose waveform exists in a home patient folder (any `all_duplicate_raw_gcs_uris` under `/normal/`, `n = 87` OOF / `26` test) vs. all other abnormals (`n = 258` OOF / `26` test) against all normal controls. The decision statistic is the **pair-weighted within-fold gap** (plus the dominant-home-fold gap); a value `> 0.10` sets `shortcut_review_flag`, which excludes the model from automatic selection unless a human reruns with `--include-shortcut-flagged`. The audit is underpowered (~47% of home positives come from one sustained-tachycardia subject), so it is a review prompt, not a significance test. Pre-2026-12-21 reports used `primary_raw_gcs_uri` and a `|pooled gap| > 0.055` rule that, owing to a bug, never ran in `transfer_v2`. Full policy: [`docs/model_selection.md`](../docs/model_selection.md).

Model ranking, ensemble inclusion, and Test-reporting rules are specified in [`docs/model_selection.md`](../docs/model_selection.md). For complete directory layouts, file schemas (`metrics.json`, `*_predictions.parquet`, `*_quality_predictions.parquet`, `evaluation_report.json`), and Cedar vs. local storage rules, see [`docs/outputs_schema.md`](../docs/outputs_schema.md).

---

## Naming & Structure Convention for Future Reports

Every completed experiment suite added to `results/` should follow this structure:

- **Report path:** `results/<version>_<YYYYMMDD>_<slug>.md` (e.g., `results/v2_20261221_transfer.md`)
- **Figures directory:** `results/figures/<version>_<YYYYMMDD>_<slug>/` containing:
  - `eval1_roc_pr_frontiers.png`
  - `eval1_champion_confusion_and_subtypes.png`
  - `eval2_triage_coverage_tradeoff.png`
- **Two-part report layout:**
  - **Part 1: Human-Readable Summary** — what changed, main findings (including shortcut audit), Evaluation 1 & Evaluation 2 summary tables, and embedded plots.
  - **Part 2: Detailed Technical Reference & Audit Trail** — exact git commit SHA, configs, Cedar/Beaker job IDs & run ledgers, GCS archive URI, full standalone/ensemble leaderboard, per-fold ROC/PR table, recording-source shortcut audit table, operating points, full `0%–20%` triage table, quarantine inspection, and held-out test false-negative table with `recording_id` and raw GCS URIs.

See [`AGENTS.md`](../AGENTS.md) / [`CLAUDE.md`](../CLAUDE.md) for the step-by-step agent checklist for updating documentation after new runs complete.
