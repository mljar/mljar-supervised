# Maintain runnable documentation recipes

Keep user-facing code in `examples/scripts/`. These standard-library tools sync
that code into docs downloads and fenced examples; they do not train models.

```bash
python examples/docs/generate_custom_validation.py
python examples/docs/generate_custom_validation.py --check
python examples/docs/generate_getting_started.py --check
```

Edit the grouped/time script for code changes and
`docs/docs/features/custom-validation.md` for explanations. The generator owns
the marked code blocks. Record real runs separately before updating diagrams,
metrics, or evidence under `docs/docs/assets/custom-validation/`. Preserve the
logs, exact source copies, full models, reports, and split indices under
`performance-results/`. The synthetic data here teach validation mechanics;
do not present their scores as real-domain benchmarks.

## Report screenshots

Getting started uses `examples/scripts/getting_started_housing.py`. Run it in
a fresh directory with the published 1.4.0 package. Preserve the script, logs,
complete models and evaluation evidence under `performance-results/`. The
recorded 2026-12-02 run is `docs-housing-140-20261202`.

`generate_getting_started.py` synchronizes the homepage code block, downloadable
script and displayed results from `assets/getting-started/run-summary.json`.
It does not train models or update the recorded results. After a new measured
run, update that evidence and export the actual report:

```bash
python examples/docs/export_report_example.py \
  performance-results/docs-housing-140-20261202 \
  docs/docs/assets/getting-started --results-dir AutoML_Housing \
  --model 4_Default_LightGBM --leaderboard-height 600 --model-height 820 \
  --description 'California Housing example trained and reported with published MLJAR AutoML 1.4.0.'
python examples/docs/generate_getting_started.py
```

The report guide uses a completed public-data example, not fabricated UI or a
fresh benchmark. Export the saved HTML, its linked audit files, and screenshots:

```bash
python examples/docs/export_report_example.py \
  performance-results/rc21-example-report-20261202 \
  docs/docs/assets/report-guide --model 15_LightGBM
```

This command requires Google Chrome. It captures the actual leaderboard and
opens a model through the report's navigation. It never trains models or edits
their scores. `evidence.json` records training provenance, browser version and
the exported report hash. When replacing this example, update its description
in `docs/docs/features/reports.md` too. Keep historical tutorial screenshots
with their original run results rather than relabeling them as new training.

## Concrete strength and customer churn (1.4.0)

The 2026-12-03 refresh used the published 1.4.0 package and Python 3.11.10,
with two CPU threads and a 120-second budget per script. Full scripts, dataset
snapshots, split indices, stdout/stderr, models, reload predictions and resource
measurements are preserved under
`performance-results/docs-tutorials-140-20261203T095344Z/`.

For each tutorial, `evidence.json` identifies the recorded run through `plot_run`
and stores metrics, timings, validation scores and ensemble weights. The console
panel reads a contiguous excerpt in `training-output.txt`; `run-output.txt` is
the complete stdout. Update these only from a new measured run, then regenerate:

```bash
python examples/notebooks/generate_concrete_strength.py
python examples/notebooks/generate_customer_churn.py
```

Export reports into a temporary directory first: the exporter's `evidence.json`
contains capture metadata, while the tutorial's file with that name contains
training evidence. For example:

```bash
python examples/docs/export_report_example.py \
  performance-results/docs-tutorials-140-20261203T095344Z/concrete_strength \
  /tmp/concrete-report-capture --results-dir run/automl \
  --model 4_Default_LightGBM --leaderboard-height 610 --model-height 900 \
  --description 'Concrete strength tutorial trained and reported with published MLJAR AutoML 1.4.0.'
```

Copy the unchanged report and its linked files into the tutorial assets folder.
Use `run-report.png` for the leaderboard capture and `model-report.png` for the
model capture. Record the capture metadata and image hashes in
`media-evidence.json`. The concrete importance image comes from the saved model's
`permutation_importance.png`; the test scatter and churn confusion matrices
come directly from their scripts. Review captions against the actual selected
model and scores before regenerating notebook downloads.

## Fairness tutorials (published 1.4.0)

The binary, multiclass and regression tutorials have standalone scripts under
`examples/scripts/` (`binary_classifier_adult_fairness.py`,
`multi_class_drug_fairness.py`, `regression_housing_fairness.py`). Each uses a new
output directory, a 120-second budget, two CPU threads, ordinary 8-fold CV, and a
separate 20% test set. The regression example uses California Housing with fixed
geographic groups, not Boston Housing.

Run scripts in an isolated environment with `mljar-supervised==1.4.0`, outside
the checkout import path. Preserve the completed `automl` directory. To repeat
only evaluation, pass the original `--output` and `--data` with `--evaluate-only`.
Do not rerun training to refresh a screenshot or repair an evaluation artifact.

Audit each saved run with the same pandas/numpy/scikit-learn environment:

```bash
python examples/docs/audit_fairness_example.py /path/to/run
```

This checks source-row identities, train/test separation, all eight ordinary CV
folds, mean-fold task metrics, pooled fairness ratios, held-out group metrics,
and the example's recorded fresh-process reload comparison. Classification
selection rates are rounded to four places before the ratio, matching 1.4.0.
Do not infer a passed fairness constraint merely because AutoML returned a model.

The assets under `docs/docs/assets/fairness-{binary,multiclass,regression}` include
measured evidence, logs, source row splits, the original interactive reports,
and screenshots of their validation fairness sections. Use
`export_report_example.py --section-heading 'EXACT VISIBLE HEADING'` to capture
such a section in addition to the leaderboard/model views. Section capture uses
Chrome DevTools to scroll the real report and needs `websocket-client`
(`python -m pip install websocket-client`). It does not edit the report or scores.
Inspect every screenshot before publishing it. Keep report/screenshot hashes in
`media-evidence.json`, and the audited script hash in `evidence.json`.

After editing prose or deliberately refreshing run evidence:

```bash
python examples/docs/generate_fairness.py
python examples/docs/generate_fairness.py --check
```

The generator updates all three notebooks, downloadable scripts, configuration
snippets, and result tables. It compiles notebook code cells and checks the
script/report/screenshot hashes without fitting models. Docs CI runs `--check`.

## Titanic tutorial

`examples/scripts/binary_classifier_Titanic.py` uses a checksum-pinned labeled
training CSV, seven inputs, a ticket-grouped final test split, and three internal
grouped CV folds. It runs with published 1.4.0, two CPU threads and a 120-second
budget. The previous external test-label file is no longer used.

Run in an isolated environment outside the source import path, then verify the
saved result without retraining:

```bash
python examples/docs/audit_titanic.py /path/to/run --data /path/to/data.csv
python examples/docs/export_report_example.py /path/to/run /tmp/titanic-media \
  --results-dir automl --model 3_Linear \
  --leaderboard-height 610 --model-height 640 \
  --description 'Titanic tutorial trained and reported with published MLJAR AutoML 1.4.0; separate ticket-grouped test evaluation.'
```

Choose the model from the actual run; do not assume future runs select the same
one. Inspect both screenshots. Preserve measurements, raw output, source checks,
audits, and capture hashes in `docs/docs/assets/titanic/`. The source review there
records the full 891-row label/input cross-check against a second pinned mirror.

```bash
python examples/docs/generate_titanic.py
python examples/docs/generate_titanic.py --check
```

This updates `examples/notebooks/Titanic.ipynb`, the downloadable notebook/script,
training snippet, and measured result table. It compiles each cell and checks
script/report/image hashes. The recorded notebook also executed all eight code
cells against the saved run with `evaluate_only=True` and `AutoML.fit` blocked;
the script exercised the training path. No second training run was needed.

The Iris and Getting started interactive reports received a separate navigation
cleanup: only the redundant top-level “Model blueprints” link list was removed.
Their evidence records both report hashes and the change; model diagrams,
leaderboard navigation and scores remain from their original runs.

## Validation and explainability refresh (1.4.0)

The grouped and time-ordered scripts were checked with published 1.4.0 in
`performance-results/docs-validation-140-20261203T112130Z/`. Each used two CPU
threads and a 60-second budget. `audit_custom_validation.py RUN_DIRECTORY`
verifies the exact saved fold indices, group/time isolation, all validation MAEs,
test metrics and recorded fresh-process reload predictions without fitting.

The audit exposed target misalignment in the prediction CSV export after
`predict()` reset its input index. The scripts now pass copies and assign targets
positionally. The final exports were recovered with `--evaluate-only`, with
`AutoML.fit` blocked and every saved model artifact hash checked unchanged.
The original training scripts/logs and erroneous exports remain in the local run.
The prior beta evidence is retained as `evidence-1.4.0b1.json`.

`generate_custom_validation.py --check` also verifies the measured asset hashes
and the current audited scripts. Update evidence deliberately after a new run or
an audited evaluation-only correction; do not relabel old training as a new run.

The explainability guide uses unchanged saved plots from the published 1.4.0
Housing and Iris examples, plus coefficients from Titanic. The image provenance
is in `assets/explainability/evidence.json`; run
`python examples/docs/check_explainability.py` to verify its checksums.
All seven images were visually inspected. The model-level SHAP importance image
is used because the individual Housing learner summary has overlapping bars;
that separate plotting issue is recorded in `REVIEW.md`.

## Prediction-app tutorials (1.4.0)

The classification/regression app pages reuse the verified Titanic and Getting
started Housing model directories. They do not train a second set of models.
The 2026-12-03 export/runtime checks are preserved under
`performance-results/docs-apps-140-20261203T113351Z/`.

Use a separate environment with `mljar-supervised[apps]==1.4.0`, Mercury 3.2.12,
and the generated scikit-learn/joblib requirements. Run outside the checkout
import path. Export into a new workspace with the standalone
`examples/scripts/create_prediction_app.py`. Export may update the source
`report_structured.json`; fitted model artifacts must remain unchanged.

```bash
python examples/docs/audit_prediction_app.py APP_DIR ORIGINAL_RESULTS INPUT_CSV
```

This blocks AutoML training, compares the default form and every CSV prediction
against the saved model, checks reordered input columns/extra columns, verifies
the downloadable CSV payload, and tests the missing-column error. It writes
reference predictions and a five-row sample next to `APP_DIR`.

Start Mercury on localhost. With Playwright and Google Chrome installed:

```bash
python examples/docs/capture_prediction_app.py http://127.0.0.1:8000 RUN_DIR
```

This captures the real running notebook UI, checks the visible default prediction,
uploads the sample through the browser, downloads the actual output, and compares
it with the audited predictions. Batch screenshots scroll the actual table to
its prediction columns. It changes no data, CSS, or model parameters. Inspect all
four screenshots before copying them into `assets/prediction-apps/` and updating
their hashes/evidence. The full runtime workspaces and server logs stay local.

```bash
python examples/docs/generate_prediction_apps.py
python examples/docs/generate_prediction_apps.py --check
```

The generator syncs the export-script download and page snippets, and verifies
recorded media, sample CSVs and prediction-file hashes. It never trains, exports,
starts a server, or publishes an app. Docs CI runs the check.

## Random-data experiment (1.4.0)

`examples/scripts/binary_classifier_random.py` fixes the seeds before training,
uses 1,000 development rows and evaluates the validation-selected model on
5,000 independently generated rows. Keep model selection separate from test
evaluation; never choose a seed or a candidate to make the test results look
better. The first 1.4.0 run is preserved under
`performance-results/docs-random-140-20261203T120200Z/`. Training completed once;
an incorrect evaluation path was corrected with `--evaluate-only`. Both source
versions and the original error log remain with the run.

Run `examples/docs/audit_random.py RUN_DIRECTORY` in the ML runtime to check the
saved data, split indices, all validation AUCs, ensemble weights and test/reload
predictions without fitting. `generate_random.py` synchronizes the tutorial's
measured tables, script download and self-contained notebook from committed
evidence; its `--check` mode runs in docs CI and does not train. Refresh
`assets/random/evidence.json` only from a measured, audited run. The separate
`media-evidence.json` records actual report captures.

## IP addresses (1.4.0)

`examples/scripts/binary_classifier_ip_addresses.py` runs a tiny synthetic
Decision Tree example with one CPU thread and a 30-second budget. The measured
run, exact script, model and logs are preserved under
`performance-results/docs-ip-140-20261203T121900Z/`. The script saves predictions
and a fresh-process reload comparison inside `AutoML_IP/example/`.

Run `examples/docs/audit_ip_addresses.py RESULTS_PATH` using the installed 1.4.0
package, outside the checkout's import path. It inspects saved preprocessing,
checks the numeric feature table and input edge cases, and never trains another
model. Its use of preprocessing internals is for documentation verification,
not a user-facing API recommendation.

`generate_ip_addresses.py` syncs the downloadable script, code snippet, measured
predictions and feature table from `assets/ip-addresses/evidence.json`. Use its
`--check` mode in CI. Refresh evidence deliberately after changing the example;
do not relabel an old run. This example teaches preprocessing, not test accuracy
on network traffic. No report screenshot is needed for its numeric feature table.

## Dependency and license review (1.4.0)

`assets/acknowledgments/dependency-license-inventory.json` records the release
wheel checksum, its requirements/extras, reviewed package versions, metadata
URLs and hashes, inspected license-file paths/hashes, and pinned model-card
and license sources. The beta review is preserved in a separate JSON file.
These are review records, not a fully resolved environment or a complete SBOM.

The 2026-12-04 raw metadata, downloaded wheels/source archives, extracted notices
and collection scripts are retained under
`performance-results/docs-licenses-140-20261204/`. No models were downloaded or
trained for this review. The Kumo and TabICLv2 review fetched only their pinned
license/model-card documents, and checked the TabICLv2 notice in the SDM wheel.

Run `python examples/docs/check_dependency_licenses.py` to check the committed
review offline against the dependency declarations, extras, model revisions,
shipped MLJAR/pytabkit notices and docs version links. It does not resolve or
install packages or fetch current licenses. When declarations change, review
the new release artifacts before refreshing the inventory and page. Do not
change the review date without collecting evidence.
