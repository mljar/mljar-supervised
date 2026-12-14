# README examples and media

These files support the 1.4.0 README. Numerical results come from recorded runs;
capability diagrams do not imply a performance ranking.

## Quickstart

Run in a fresh working directory, outside a source checkout:

```bash
python -m venv .venv
# Linux/macOS; on Windows use .venv\Scripts\activate
source .venv/bin/activate
python -m pip install 'mljar-supervised==1.4.0'
python /path/to/mljar-supervised/examples/scripts/quickstart.py
```

The script uses the 150-row Iris dataset bundled with scikit-learn: four flower
measurements, three species, 120 training rows and 30 held-out test rows. The
split is stratified with seed 42. The label mapping is 0 = setosa,
1 = versicolor, 2 = virginica. These are teaching examples, not a scientific
species-identification evaluation.

Recorded on 2026-12-03 with published MLJAR AutoML 1.4.0 and Python 3.11.10
on Linux. The script uses `AutoML()` defaults: Explain mode, all available CPU
threads (`n_jobs=-1`), a one-hour training budget, and the default algorithm set.
The run finished training in 20.84 seconds and achieved 29/30 correct test
predictions. Reload reproduced the three saved-row predictions; a fresh process
also evaluated all 30 test rows. Runtime and scores can vary by machine.

- [Recorded output](../../docs/docs/assets/readme/quickstart-output.txt)
- [Package versions](../../docs/docs/assets/readme/environment.json)
- [Run summary](../../docs/docs/assets/readme/quickstart-summary.json)
- Full local models/logs: `performance-results/readme-default-140-20261203T092429Z/`.

The README's code blocks are copied from the marked sections of
[quickstart.py](../scripts/quickstart.py). Check them with:

```bash
python examples/readme/check_readme.py
```

The automatic-documentation screenshots come from this same 1.4.0 run.
Export the saved report and capture its leaderboard and Random Forest page with:

```bash
python examples/docs/export_report_example.py \
  performance-results/readme-default-140-20261203T092429Z \
  docs/docs/assets/readme/iris-report --results-dir AutoML_1 \
  --model 6_Default_RandomForest --leaderboard-height 680 --model-height 1040 \
  --description 'Iris quickstart trained with AutoML() and published MLJAR AutoML 1.4.0; default Explain mode.'
```

[Capture evidence](../../docs/docs/assets/readme/iris-report/evidence.json) records
the source report hash and browser version. The published HTML subsequently had
only its redundant top-level blueprint link list removed; both original and
updated hashes are recorded. The model diagrams and scores are unchanged.

The README uses fresh 3× captures: 2520 × 2040 pixels for the leaderboard and
2520 × 3120 for the model page. The logical viewport remains 840 pixels wide;
Chrome renders the HTML at higher pixel density instead of enlarging an old PNG.
Recapture the existing exported report without training or replacing its HTML:

```bash
python examples/readme/capture_report.py docs/docs/assets/readme/iris-report
```

The `@3x.png` filenames avoid cached low-resolution images. Capture evidence
records the device scale, browser version, and hashes of the new screenshots.

The README console block only shortens the absolute run-directory prefix; the
linked raw output is preserved verbatim.

## Feature engineering and fairness

Run the standalone [example generator](run_feature_examples.py) in a fresh output
folder with the original `1.4.0b1` beta installed:

```bash
python /path/to/mljar-supervised/examples/readme/run_feature_examples.py
```

It creates three saved AutoML runs, their HTML reports, and `measurements.json`.
It uses synthetic data to demonstrate API behavior, not a domain benchmark.

Feature engineering uses 500 rows with length, width, and material inputs. The
target is length × width plus a material effect and noise. The holdout contains
125 rows; the remaining 375 rows use one fixed 80/20 training/validation split.
The Linear models have matching algorithm settings; each transformed model has
its own learned coefficients. Original, golden-feature, and compact-discovery
validation RMSE values are 3.660, 1.959, and 0.473. The selected model's held-out
MAE is 0.482. The chart shows validation RMSE, not test MAE. Transformation search
uses additional compute; this is not an equal-compute comparison.

Fairness uses 800 synthetic rows, two artificial groups, and a correlated proxy.
Standard and mitigation runs use the same 600 training rows and 200 test rows.
Both use Linear and the saved AutoML decision threshold for that fitted model.
The mitigation run requests demographic parity ratio >= 0.8. On test rows:

| Measurement | Standard | With mitigation |
| --- | ---: | ---: |
| Accuracy | 0.775 | 0.740 |
| Group A positive prediction rate | 0.410 | 0.500 |
| Group B positive prediction rate | 0.860 | 0.820 |
| Demographic parity ratio | 0.477 | 0.610 |

The ratio is the smaller positive prediction rate divided by the larger one.
The test ratio remains below the chosen threshold. These artificial groups have
no demographic meaning; the experiment does not demonstrate real-world fairness.
The fairness training search is given additional mitigation opportunities, not
forced to use the same amount of compute as the standard run.

- [Measurements](../../docs/docs/assets/readme/measurements.json)
- [Training log](../../docs/docs/assets/readme/features-fairness-output.txt)
- [Feature leaderboard](../../docs/docs/assets/readme/feature-leaderboard.csv)
- [Generated feature definitions](../../docs/docs/assets/readme/feature-transformations.md)

Regenerate the charts and editable SVG diagrams from a recorded run:

```bash
python examples/readme/render_media.py performance-results/readme-visual-b1
```

Rendering needs matplotlib, numpy, and pandas. The charts have a white background,
MLJAR colors, explicit values, and text labels; color is not the only distinction.
The README uses vector SVG charts for sharp text at any zoom. PNG copies are
exported at 320 dpi for other uses.

Regenerate the vector tutorial previews from saved predictions and metrics:

```bash
python examples/readme/render_tutorial_previews.py performance-results/docs-tutorials-140-20261203T095344Z
```

This verifies the concrete dataset hash and recorded MAE, and the churn confusion
matrix counts. It does not train models or change the recorded results.

## Media sources

| Asset | Source and interpretation |
| --- | --- |
| Iris leaderboard and Random Forest report | Actual default 1.4.0 quickstart; [capture evidence](../../docs/docs/assets/readme/iris-report/evidence.json) |
| Feature comparison | Measured synthetic beta run, rendered by `render_media.py` |
| Fairness comparison | Measured synthetic beta run, rendered by `render_media.py` |
| Model families | Editable SVG capability diagram; not a benchmark or screenshot |
| App workflow | Editable SVG workflow diagram; not a screenshot |
| Tutorial preview charts | Existing measured concrete-strength and customer-churn tutorials |

The Iris app was exported with published beta 1 and opened locally with Mercury
3.2.13. Its single-row page loaded four numeric controls and displayed class 1
with probability 0.988 for the initial input. Browser screenshot capture failed,
so no app screenshot is claimed or fabricated. The app files and server log are
under `performance-results/readme-visual-b1/`.

Still to capture: a real app screenshot and short single/batch walkthrough, and
a measured foundation-model comparison on a suitable dataset. The README uses
capability diagrams until that evidence is available. Studio media also remains
part of the separate release tutorial plan.

## Validation

The custom metric snippet was checked by hand (3.5 without weights, 3.75
with weights `[3, 1]`) and through a small beta fit/predict run. Structured
report access returned a dictionary. The strict documentation build passed,
and 57 distinct README targets were checked against repository files and the
local docs build. This is not a live deployment check.

The original beta media were checked separately. The current Iris report
screenshots are captured from the published 1.4.0 report and visually reviewed.
Mobile and dark-mode review of the complete README remains separate.

## README header

The header combines the official MLJAR vector mark from
`website-mljar/public/images/logo/logo_blue_white.svg` with an AutoML wordmark.
The copied mark is at `docs/docs/images/brand/mljar-mark.svg`; only editor metadata
was removed. Light and dark variants use the same logo geometry.
The buttons retain the original style: navy Quickstart with white text, and
white Tutorials and Studio buttons with navy text and light-blue outlines.
Their `button-*-classic.svg` filenames avoid cached versions of the colored buttons.

Regenerate both lockups and the leaderboard preview with:

```bash
python examples/readme/render_header.py
```

The preview reads `docs/docs/assets/readme/quickstart-leaderboard.csv`, copied
from the default 1.4.0 quickstart run. It sorts by validation log loss; it is
an illustrated table of actual results, not a screenshot. The README uses actual
report screenshots; this illustration is retained as a derived asset. The tests
badge shows the live workflow status.
