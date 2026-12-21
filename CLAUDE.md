# Claude & Coding Agent Instructions (`ultrasound-heart-v2`)

## Cedar Documentation (Remembering Cedar)

### Where the documentation is

- Cedar Web Portal: `https://cedarai.org`
- Agent Documentation Base URL: `https://docs.cedarai.org/agent/dWRhNlejecwnrkrqBSHOxeiArbFfVNX7/`
- Page Index: `https://docs.cedarai.org/agent/dWRhNlejecwnrkrqBSHOxeiArbFfVNX7/llms.txt`

### If a documentation link stops working

If a documentation URL returns HTTP 404 (or redirects to a sign-in page), run:

```sh
cedar agent-docs get --format json
```

Use the returned `agentDocsUrl` and `llmsTxtUrl` to replace the saved URLs above, confirm the page index loads, and retry the documentation request.

Use the existing Cedar CLI sign-in (`cedar auth whoami`). If it has expired, ask the user to run `cedar auth login`. Never save sign-in codes or tokens in repository files. If agent docs are not configured or discovery fails, tell the user rather than guessing a URL.

## Repository Conventions & Compute Rules

- **Python & Tooling:** Python `>=3.12` managed via `uv`. Run `uv run pytest -v` and `uv run ruff check .` before submitting remote jobs.
- **Cedar GPU Limit:** When running experiments on Cedar GPUs (`scripts/launch_cedar.py`), use at most `10` concurrent GPUs (`MAX_CONCURRENT_CEDAR_GPUS = 10`), checkpoint progress to `$CEDAR_OUTPUTS_DIR` (`/output`), handle `SIGTERM` with exit code `143`, and stage dataset/code bundles via `/workspace` onto `/scratch` NVMe.
- **Legacy Beaker Limit:** Legacy Beaker launches (`scripts/launch.py`) remain capped at `<= 2` concurrent GPUs (`MAX_ALLOWED_GPUS = 2`).

## Model Selection Rules (canonical spec: [`docs/model_selection.md`](docs/model_selection.md))

1. **Rank standalone models by pooled OOF composite** (`0.5 * OOF ROC-AUC + 0.5 * OOF PR-AUC`); report Brier, log-loss, per-fold mean ± std, and `pooled_minus_mean_fold_roc` (cross-fold drift) as diagnostics only.
2. **Shortcut audit = human-review warning:** flag when the pair-weighted within-fold or dominant-home-fold home-vs-other gap is `> 0.10` (home = any `all_duplicate_raw_gcs_uris` under `/normal/`). Flagged models are excluded from selection by default; `--include-shortcut-flagged` only after a human review. The audit is underpowered (~47% of home positives are one tachycardia subject), so always show the CI and concentration.
3. **Report two systems: *original* and *best*.** Original = prior canonical champion (`--reference-model`, default `v1_best_2d_plus_1d_logit_blend`). Best = highest-OOF-composite model whose OOF-composite gain over the original has a paired patient-cluster bootstrap 95% CI entirely above 0 (ensembles must also clearly beat their best member). If nothing clears the bar, the original stays champion. Enforced automatically; `--allow-unproven-gains` overrides after review. Every write-up describes **both** systems side by side.
4. **Step-by-step ensemble lift is reported, not gated:** state which added members are individually unproven, and how many candidate ensembles were screened.
5. **Test is audit-only:** never used to sort, select, threshold, or weight; always reported with cluster-bootstrap CIs and a paired Δ best vs. original.
6. **Banned:** ranking by mean per-fold AUC, `1 / count(patient_group)` weighting, "domain-balanced" ROC, `primary_raw_gcs_uri` as provenance, calibrating/z-scoring a validation fold on its own statistics, requiring every ensemble step to be individually significant.

## Documenting New Results & Outputs

Whenever a new experiment suite or evaluation finishes, update the repository documentation so future humans and agents can interpret the outputs without reverse-engineering scripts:

1. **Run the standardized evaluation suite** (`uv run python scripts/evaluate_all.py --suite <suite> [--upload-gcs]`) to generate `evaluation_report.json`, master `oof_predictions.{csv,parquet}` and `test_predictions.{csv,parquet}`, and the 3 diagnostic PNGs. Do not hand-compute test operating points on the test set; all thresholds, triage cutoffs, and ensemble weights must come strictly from OOF validation.
2. **Archive diagnostic plots in `results/figures/<version>_<YYYYMMDD>_<slug>/`** (`eval1_roc_pr_frontiers.png`, `eval1_champion_confusion_and_subtypes.png`, `eval2_triage_coverage_tradeoff.png`).
3. **Create a new writeup at `results/<version>_<YYYYMMDD>_<slug>.md`** matching the two-part layout of [`results/v1_20261123_2dfix.md`](results/v1_20261123_2dfix.md):
   - **Part 1 (Human-Readable Summary):** What changed, main findings, Evaluation 1 (100%-coverage binary) and Evaluation 2 (3-state `Green`/`Yellow`/`Red` triage) summary tables that show the **original** and **best** systems side by side (`reported_systems`), plain-language takeaways, and embedded figures.
   - **Part 2 (Detailed Technical Reference & Audit Trail):** Exact git commit SHA, configs, Cedar/Beaker job IDs and `/workspace/hs2_transfer/cedar_run_ledger_*.json` references, GCS predictions URI, full standalone/ensemble leaderboard, per-fold validation ROC/PR table, **Home-Folder Shortcut Audit** (pooled and pair-weighted within-fold `home_abn` vs. `other_abn` gaps with CI, home-group concentration, `shortcut_review_flag` and any `excluded_from_selection` / `--include-shortcut-flagged` decision; see [`docs/model_selection.md`](docs/model_selection.md)), `model_selection_leaderboard`, `ensemble_marginal_lift` (with number of candidates screened), `champion_vs_reference`, operating points (`max_youden_j`, `equal_sens_spec`, `max_f1`), full `0%–20%` triage curves (including `evaluation_2_with_learned_neural_quality` if quality heads were trained), quarantine inspection (`n = 19`), and held-out test false negatives with `recording_id` and `primary_raw_gcs_uri`.
4. **Update [`results/README.md`](results/README.md):** Add or update the suite's row in the Experiment Index table (status, original and best systems, OOF/Test ROC & PR, Eval 2 metrics, writeup/figure links, GCS URI), and update the **Current Canonical Best Published System** callout when the suite's best system clearly beats the original (`reported_systems.best != reported_systems.original`). The Test Δ is reported, never decisive.
5. **Update [`README.md`](README.md):** Update the Results & Outputs summary if the canonical best model, workflow commands, or GCS archive paths changed.
6. **Update [`docs/outputs_schema.md`](docs/outputs_schema.md):** If you add or change any output file, Parquet/CSV column, `metrics.json` key, `evaluation_report.json` section, or Cedar/local storage path, update the schema reference in the same PR/commit.
7. **Keep git clean of large/sensitive files:** Never commit `outputs/`, `data/`, `*.parquet`, `*.pt`, `*.pth`, `*.pkl`, or `.env`.
