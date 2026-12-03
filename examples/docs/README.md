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
