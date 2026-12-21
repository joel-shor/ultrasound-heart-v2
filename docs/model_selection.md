# Model Selection Policy (`ultrasound-heart-v2`)

**Policy version:** `2026-12-21` (written to `evaluation_report.json` as `selection_policy_version`)  
**Implemented in:** [`scripts/evaluate_all.py`](../scripts/evaluate_all.py), [`src/heartsounds/eval/metrics.py`](../src/heartsounds/eval/metrics.py), [`src/heartsounds/eval/shortcut_audit.py`](../src/heartsounds/eval/shortcut_audit.py)  
**Output fields:** see [`docs/outputs_schema.md`](./outputs_schema.md) §3

This document is the canonical answer to *"how do we pick models, and how do we know a result is real?"* `AGENTS.md` / `CLAUDE.md` carry a short summary that points here. If you change a rule, change it here, in the code, and in the summary together, and bump the policy version.

---

## The rules (TL;DR)

| # | Rule | Where it shows up |
| :-: | :--- | :--- |
| 1 | **Rank standalone models by pooled OOF composite** = `0.5 × OOF ROC-AUC + 0.5 × OOF PR-AUC`, computed over all 5 folds pooled into one score vector. Report Brier, log-loss, per-fold mean ± std, and `pooled_minus_mean_fold_roc` as diagnostics. | `model_selection_leaderboard` |
| 2 | **The home-folder shortcut audit is a human-review warning.** A model is flagged when its **pair-weighted within-fold gap** or its **dominant-home-fold gap** exceeds `0.10`. Flagged models are excluded from ensemble pools and champion selection *by default*; `--include-shortcut-flagged` overrides after a human review. Always show the CI and home-group concentration next to the flag. | `recording_source_shortcut_audit`, `excluded_from_selection` |
| 3 | **Every suite reports two systems: the *original* and the *best*.** The **original** is the prior canonical champion (`--reference-model`, default `v1_best_2d_plus_1d_logit_blend`). The **best** is the highest-OOF-composite model that is **clearly better** than the original. "Clearly better" means the paired patient-cluster bootstrap 95% CI of the OOF-composite gain lies entirely above 0. An ensemble must also clearly beat its own best single member. If nothing clears the bar, the original stays champion. Enforced automatically (`champion_model_by_oof` = best); `--allow-unproven-gains` overrides after a human review. | `reported_systems`, `champion_vs_reference`, `excluded_from_selection` |
| 4 | **Report, don't gate, the step-by-step ensemble lift.** For each ensemble, report the gain over every smaller ensemble it contains, and say in the write-up which added models are *individually* unproven, along with how many candidate ensembles were screened. | `ensemble_marginal_lift` |
| 5 | **Test is audit-only.** Never sort, select, tune thresholds, or pick ensemble weights on Test. Report Test with patient-cluster bootstrap 95% CIs and a paired Δ between the best and the original. | `test_*_audit_only`, `champion_vs_reference.test_audit_only` |
| 6 | **Banned:** ranking by mean per-fold AUC; `1 / count(patient_group)` sample weighting; "domain-balanced" ROC; `primary_raw_gcs_uri` as provenance; calibrating or z-scoring a validation fold with its own statistics; requiring every single ensemble step to be individually significant. | — |

All thresholds, triage cutoffs and ensemble weights still come only from OOF (see `AGENTS.md` checklist step 1).

---

## Why each rule exists

### Dataset facts that drive everything

- OOF: `6,009` recordings, `345` positives (5.7% prevalence), `301` patient groups, 5 patient-grouped folds. Test: `996` recordings, `52` positives in `27` positive groups, **`26/52` positives from a single group**.
- Nearly **all** recordings are home handheld Doppler + smartphone (STOP BLOQ). `abnormal/` is a curated review folder, **not** clinical hardware. That is why the audit compares "home-folder" abnormals against "other" abnormals, not "home vs. clinical".
- `patient_group` is asymmetric by construction ([`grouping.py`](../src/heartsounds/data/grouping.py)): home `/normal/` subjects are longitudinal folders with a median of ~123 clips; `abnormal/`-only files lack subject IDs and become mostly singleton `abn:` pseudo-groups.

### Rule 1: pooled OOF composite, not mean per-fold AUC

Deployment applies **one global threshold** to one clip at a time. Pooled OOF scores every fold's clips on a single scale, so it penalises fold checkpoints whose scores sit on different scales. Mean per-fold AUC hides exactly that. Example: `p4_m2d_vit_doppler_cp` has `0.9693` mean-fold vs. `0.9448` pooled ROC-AUC because its fold_3 negatives sit around logit `-3.65` while its fold_1 negatives sit at `-7.75`. Any fixed cutoff (Eval 1 operating points, Eval 2 Yellow budgets) inherits that drift. `pooled_minus_mean_fold_roc` is reported so that drift is visible; a value much below `0` means "ranks well within folds, miscalibrated across them".

PR-AUC gets half the weight because positives are rare (5.7%), and ROC-AUC alone saturates near `0.96–0.98`.

Caveat: Test and deployment average all 5 fold checkpoints, which partly cancels per-fold drift. So pooled single-fold OOF is slightly pessimistic for drifty models. That's acceptable: it errs toward models that are stable as single checkpoints.

### Rule 2: the shortcut audit, and why it is only a warning

**What it measures.** ROC-AUC of normals vs. *home-folder* abnormals compared with normals vs. *other* abnormals (`gap = AUC_other − AUC_home`). A large positive gap means the model detects abnormals far better when they come from curated `abnormal/` batches than when they come from home patient folders.

**Provenance definition.** A positive is "home-folder" iff **any** of its `all_duplicate_raw_gcs_uris` contains `/normal/` (87 OOF / 26 Test positives). Do **not** use `primary_raw_gcs_uri`. [`curate.py`](../src/heartsounds/data/curate.py) sets it to `sorted(uris)[0]`, so the 57 home recordings that were copied into `abnormal/` for physician review get an `abnormal/` primary URI purely because `'a' < 'n'` (that undercounts home positives as 44 / 12).

**Why within-fold, pair-weighted.** Each OOF fold is scored by a different checkpoint. A *pooled* gap therefore mixes in cross-fold calibration drift whenever home positives cluster in one fold, and they do: ~43 of 87 sit in fold_1. Within one fold, both strata are scored by the same checkpoint. The headline statistic is

```
pair_weighted_within_fold_gap = Σ_k n_home,k · n_neg,k · gap_k  /  Σ_k n_home,k · n_neg,k
```

Never use an unweighted mean or max of per-fold gaps: fold_2 has `n_home = 3`, and *every* model shows a +0.07 to +0.41 gap there from three-sample noise.

**Evidence it separates the cases we know about** (all 25 v1 + transfer_v2 runs, any-copy definition):

| Model | Pooled gap | Pair-weighted within-fold gap | Dominant fold (fold_1) gap |
| :--- | :-: | :-: | :-: |
| `v1_2d_convnext_tiny_imagenet` | +0.224 | **+0.148** | +0.273 |
| `p5_papagei_envelope_mil` | +0.138 | **+0.118** | +0.222 |
| `v1_2d_convnext_tiny_audioset` | +0.229 | **+0.107** | +0.209 |
| `p4_m2d_vit_doppler_cp` | +0.087 | +0.018 | +0.033 |
| `p4_dasheng_base_doppler_cp` | +0.079 | +0.008 | +0.007 |
| every other run | −0.023 … +0.025 | −0.007 … +0.025 | ≤ +0.041 |

M2D and Dasheng look bad on the pooled gap only because of cross-fold drift (Rule 1 already penalises that). They are not shortcut models.

**What the "shortcut" actually is.** It is not recording acoustics or codecs. Removing every `.mp4` / "Copy decoded" / Clipchamp file barely moves the v1 gap (+0.224 → +0.208). Removing one subject, `subj:14-22 480/20-30 LOW TITER`, erases it (+0.224 → 0.000). That subject holds ~41 of the 87 home-folder positives. It is a sustained, very regular ~180 BPM fetal tachycardia (RMSSD ≈ 0.07 s), while most other positives are irregular ectopy (PAC/AVB, RMSSD ≈ 0.14 s). When fold_1 is held out, models that learned "irregularity/timbre" instead of absolute rate miss it. **The audit is effectively a single-subject generalization check for sustained tachycardia.**

**Why it is not an automated pass/fail gate.**
- Underpowered: ~12 home patient groups, ~47% of home positives from one subject. Patient-cluster bootstrap 95% CIs on the gap span ~0.3 AUC, and **their lower bounds are below 0 for every model, including v1 ImageNet** (`[-0.027, +0.456]` pooled). A "CI lower bound > X" gate would never fire.
- The `0.10` threshold was tuned on only three known-bad cases.
- The old rule (`|pooled gap| > 0.055`, primary URI) was inside bootstrap noise, conflated drift with shortcuts, and, because of an operator-precedence bug fixed on 2026-12-21, never actually ran.

**Default behaviour.** Flagged models are excluded from automatic ensemble pools and champion selection (the conservative choice). The exclusion and its reasons are recorded in `excluded_from_selection`. A reviewer may rerun with `--include-shortcut-flagged`; the report then records `include_shortcut_flagged: true`, and the write-up must explain the decision.

**Reviewing a flag.** Look at `per_fold`, `top_home_patient_group` / `top_home_group_share`, and the CI. Ask whether the gap is driven by the single tachycardia subject (a real clinical blind spot for that model: missing sustained tachycardia) or by something new.

### Rule 3: report the original and the best

Ensemble OOF predictions come from `fit_nested_simplex_logit_blend` / `fit_nested_stacker` ([`ensemble.py`](../src/heartsounds/eval/ensemble.py)), where weights are fit on the other 4 folds, so ensemble OOF is honest. All comparisons use `paired_cluster_bootstrap_delta`: both systems are scored on the *same* resampled patient groups, so shared variance cancels.

**Why two systems.** A new system is only worth adopting if it is clearly better than what we already have. So the decision question is always "does it beat the original?", not "is it the top of the leaderboard?". The write-up describes both: the original (what we'd keep if v2 had not happened) and the best (the strongest system that has *earned* replacing it). Readers can then weigh the gain against the extra complexity.

**Worked example** (transfer_v2, policy `2026-12-21`; original = `v1_best_2d_plus_1d_logit_blend`, OOF composite `0.9120`):

| Candidate | Models | OOF composite | Δ vs. original [95% CI] | Clearly better? |
| :--- | :-: | :-: | :-: | :-: |
| `v2_best_2d_plus_1d_logit_blend` (p2 2D + p2 1D) | 2 | 0.9282 | +0.0163 [−0.0057, +0.0428] | no |
| `v2_3family_2d_1d_vit_blend` (+ EAT) | 3 | 0.9344 | +0.0224 [+0.0043, +0.0464] | yes |
| `v2_top_transfer_logit_blend` | 6 | 0.9333 | +0.0213 [+0.0030, +0.0462] | yes |
| `v2_multifamily_stacker` (+ EAT + MERT) | 4 | 0.9365 | +0.0245 [+0.0055, +0.0497] | yes |
| **`v2_multifamily_logit_blend`** (+ EAT + MERT) | 4 | **0.9366** | **+0.0246 [+0.0065, +0.0493]** | **yes → best** |

So the **best** system is `v2_multifamily_logit_blend`. The simplest new system that is also clearly better than the original is the 3-model `v2_3family_2d_1d_vit_blend`. The two-model v2 blend is *not* clearly better than the original, so there is no reason to prefer it over v1.

### Rule 4: step-by-step lift is reported, not gated

`ensemble_marginal_lift` also compares each ensemble with every smaller ensemble it contains:

| Step | Δ OOF composite [95% CI] |
| :--- | :-: |
| 2D + 1D → + EAT | +0.0061 [−0.0001, +0.0154] |
| + EAT → + EAT + MERT | +0.0023 [−0.0016, +0.0078] |
| 2D + 1D → + EAT + MERT (both at once) | +0.0084 [+0.0005, +0.0214] |

Neither EAT nor MERT is individually proven, but together they are. That is why this is a diagnostic and not a gate. A rule requiring *each* step to be significant (briefly enforced on 2026-12-21) chose the two-model v2 blend, which cannot be shown to beat the original. Small, real contributions are often too small to prove one at a time. The write-up must still say plainly which members are individually unproven and how many candidates were screened (`n_ensemble_candidates_screened`).

**Borderline cases.** The bootstrap uses a fixed seed (`42`), so results are reproducible. Still, a lower bound within ~0.001 of zero can flip with a different seed or resample count (EAT's step passed in 1 of 10 seeds). When a decision is that close, say so in the write-up.

### Rule 5: Test is audit-only

- It is small and clustered: 27 positive groups, half the positives from one subject, ~2–3 point cluster-bootstrap CIs on ROC-AUC.
- Its composition differs from OOF: 100% of Test negatives come from `/normal/`, and half of Test positives are home-folder recordings.
- Historical Test-vs-OOF reversals (v1 ImageNet `0.890` OOF → `0.972` Test; AudioSet `0.900` → `0.975`) show that Test rewards models OOF correctly penalised.

So Test numbers are reported with CIs and a paired Δ between the best and the original, never used for ordering.

### Rule 6: rejected alternatives (and why)

| Proposal | Why it is banned |
| :--- | :--- |
| Rank by mean per-fold ROC-AUC | Hides cross-fold calibration drift that breaks a fixed deployment threshold (Rule 1). |
| Weight samples by `1 / count(patient_group)` | `abn:` singleton pseudo-groups get weight 1 while home subjects with 100–200 clips get ~1/150. That hands **98.9%** of OOF positive weight (99.7% on Test) to `abnormal/`-only positives, erases the home folders, and ranked a drift-afflicted model #1. |
| "Domain-balanced" ROC (`0.5·AUC_home + 0.5·AUC_other`) | Gives half the selection vote to the ~87-clip home stratum, of which ~47% (80% under the primary-URI definition) is one patient. |
| `primary_raw_gcs_uri` for provenance | Alphabetical artifact (see Rule 2). |
| Platt / temperature / z-score using a validation fold's own labels or statistics | Transductive leakage; impossible at deployment, where one clip arrives at a time. Calibration may only be fit inside the 4 training folds. |
| Gate on "bootstrap CI lower bound of gap > 0.055" | Never fires, even for known-bad models (Rule 2). |
| Require every ensemble step to be individually significant | Rejects jointly real gains made of individually small parts (Rule 4) and, on transfer_v2, picked a system that cannot be shown to beat the original. |

---

## Reading the report quickly

1. `reported_systems` (`original`, `best`), `champion_model_by_oof` (= best), and `excluded_from_selection` (who was barred, and why).
2. `champion_vs_reference`: paired Δ best vs. original. OOF decides; Test is audit-only.
3. `model_selection_leaderboard`: already sorted by OOF composite; `vs_original` per row. Check `fold_stability.pooled_minus_mean_fold_roc` for drift and `shortcut_review_flag` for review items. Test columns are suffixed `_audit_only`.
4. `ensemble_marginal_lift`: `clearly_beats_best_member` (gate) and `vs_nested_sub_ensembles` / `nested_steps_all_clear` (diagnostic), plus the number screened.
5. `recording_source_shortcut_audit.<model>`: per-fold gaps, concentration, CI.
