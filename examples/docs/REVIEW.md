# Documentation review after 1.4.0

Reviewed 2026-12-03. This is a maintenance checklist, not a claim that every
example or installation combination has been executed again. Paths below are
relative to `docs/docs/`.

## Completed or current

| Pages | Evidence and action |
| --- | --- |
| `index.md`, README quickstart | Published 1.4.0 Housing/Iris runs, current report captures and reload checks. |
| `tutorials/concrete-strength.md`, `customer-churn.md`, `titanic.md` | Published 1.4.0 runs, held-out evaluation, current reports, scripts and notebooks. Fixed the remaining beta environment description in the churn dataset review. |
| Three fairness tutorials | Published 1.4.0 runs with ordinary CV and separate held-out group metrics. Report captures refreshed. |
| `features/reports.md` | Report UI is current. The nested example intentionally displays saved RC21 models and says so; do not relabel them as newly trained 1.4.0 models. Removed stale beta wording about the linked tutorials. |
| `features/custom-validation.md` | Reran grouped/time recipes on published 1.4.0, Python 3.11.10. Audited saved fold indices, every candidate's validation MAE, test metrics and fresh-process reload. Fixed target alignment in CSV exports and recovered evaluation without retraining. Updated install instructions and evidence. |
| `features/explain.md` | Replaced all seven external plot references with actual saved 1.4.0 images. Replaced the old coefficient table with Titanic's three fold learners. Corrected SHAP exclusions/limits and explained model-output scale. |
| `features/algorithms.md` | Replaced stale beta TFM installation guidance; dependency pin checked against `setup.py`. |
| `tutorials/random.md` | Retained the explicitly historical experiment and pinned source links. Updated references to the current release/install guide; did not relabel old scores. |
| App tutorials and `features/apps.md` | Reused verified 1.4.0 Titanic/Housing models, exported with published 1.4.0, ran Mercury 3.2.12 locally on Python 3.11.10. All 179/1,000 held-out rows matched. Verified real browser form output, CSV upload and download; captured four app screenshots. Corrected local_app workspace regeneration and largest-probability wording. No training or public deployment. |

## Remaining work, in priority order

| Priority | Pages | What remains |
| --- | --- | --- |
| 1 | `tutorials/random.md` and its script/notebook | Replace the historical experiment with a seeded current run and an untouched final test set. Rebuild plots/tables from that run, explain chance validation improvements, and preserve the original experiment link. |
| 2 | `tutorials/ip-addresses.md` | Run the exact recipe on published 1.4.0; check transformed columns and prediction/reload behavior. No report screenshots are currently embedded. |
| 3 | `acknowledgments.md` and dependency inventory | The dependency/license inventory is explicitly dated 1.4.0b2. Reconcile it against released requirements and downloaded model licenses before changing that date. Do not equate this historical inventory with a release SBOM. |
| 4 | Remaining API/algorithm references | Continue checking detailed parameter defaults, supported metrics and optional backend limits against 1.4.0 source. The targeted checks above are not a full API audit. |

## Separate report plotting follow-up

Visual inspection found overlapping bars in the saved Housing
`4_Default_LightGBM/learner_fold_0_shap_summary.png`. The separately generated
model-level `shap_importance.png` agrees with the saved importance CSV and is the
image now used in the explainability page. Investigate Matplotlib figure reuse
in `PlotSHAP.summary()` and reproduce with a pre-existing figure before changing
plotting code. Existing trained model files were not edited.

## CI checked during this pass

For `e7afeca`, Docs, Feature discovery, Optional neural models, and Native
compatibility guard all passed. The main Python 3.11–3.14 test matrix was still
running with no failed jobs at the last check. This describes that commit, not
the outcome of the subsequent documentation commit.
