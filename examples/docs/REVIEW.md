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
| — | Current review scope | No remaining identified issue in this review. Optional-backend/platform coverage remains limited to the recorded checks; this is not an exhaustive audit. |

## Housing SHAP summary repair

Fixed on 2026-12-04. `PlotSHAP.summary()` reused the current Matplotlib figure,
so bars from an earlier plot appeared beneath SHAP's bars. It now creates a
fresh figure and closes only that figure, including on rendering/saving errors.
Regression tests cover repeated calls, multiclass bars, preservation of other
figures and unchanged importance values. The new tests reproduced the failure
before the fix.

Regenerated the Housing summary from the unchanged saved LightGBM model and
its original 1,000 validation rows. All predictions and mean absolute SHAP
importances match the saved artifacts. Replaced only the summary PNG in the
local report and added the corrected image to the documentation. The original
PNG is backed up under `performance-results/docs-housing-shap-fix-20261204/`.
See `docs/docs/assets/explainability/housing-summary-repair.json` for hashes and
`examples/docs/regenerate_housing_shap.py` for the evaluation-only procedure.

## CI checked during this pass

All five workflows (Tests, Docs, Optional neural models, Native compatibility
guard and Feature discovery) passed for `0f68b48`. For the SHAP repair, 16 local
plotting tests, all eight explanation-image hash checks and the strict docs
build passed. CI for the new repair commit is checked after pushing.
