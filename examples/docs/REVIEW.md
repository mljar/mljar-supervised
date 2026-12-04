# Documentation review after 1.4.0

Reviewed 2026-12-04. This is a maintenance checklist, not a claim that every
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
| API and algorithm references | Checked published 1.4.0 validation boundaries, fairness, ensemble policy, registry defaults and optional-backend controls. Replaced obsolete Keras/search tables; corrected TFM context, estimator and precision guidance. See [audit evidence](API_REVIEW_140.md) for scope and checks. |
| `acknowledgments.md` and dependency inventory | Reconciled published 1.4.0 wheel requirements/extras, release external imports and development requirements. Rechecked 39 PyPI metadata records, five wheels, seven source archives and both pinned model revisions. Preserved the beta inventory; documented the Features Goldmine 1.1.0 packaging gap and Mercury bundled notices. Added an offline consistency check. |
| `tutorials/ip-addresses.md` | Ran the exact Decision Tree recipe on published 1.4.0, Python 3.11.10. Verified the saved 96/32 split, all nine transformed inputs, equivalent spellings, invalid input handling, schema reuse and fresh-process prediction reload. Added measured output, a script download and a CI synchronization check. |
| `tutorials/random.md` | Replaced historical tables/plots with a seeded published 1.4.0 CPU run: 750 fitting, 250 validation and 5,000 independent test rows. Audited all validation scores, ensemble blend, test metrics and fresh-process reload; preserved the historical archive link. |
| App tutorials and `features/apps.md` | Reused verified 1.4.0 Titanic/Housing models, exported with published 1.4.0, ran Mercury 3.2.12 locally on Python 3.11.10. All 179/1,000 held-out rows matched. Verified real browser form output, CSV upload and download; captured four app screenshots. Corrected local_app workspace regeneration and largest-probability wording. No training or public deployment. |

## Remaining work, in priority order

| Priority | Pages | What remains |
| --- | --- | --- |
| 1 | Report plotting | Reproduce and fix the Housing SHAP summary issue below. The reference audit did not rerun every optional backend or installation combination. |

## Separate report plotting follow-up

Visual inspection found overlapping bars in the saved Housing
`4_Default_LightGBM/learner_fold_0_shap_summary.png`. The separately generated
model-level `shap_importance.png` agrees with the saved importance CSV and is the
image now used in the explainability page. Investigate Matplotlib figure reuse
in `PlotSHAP.summary()` and reproduce with a pre-existing figure before changing
plotting code. Existing trained model files were not edited.

## CI checked during this pass

All four workflows (Tests, Docs, Optional neural models and Feature discovery)
passed for `5f5dc19`. The API review has separate local checks listed in its
evidence file; CI for its new commit is checked after pushing.
