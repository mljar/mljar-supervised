---
title: "Titanic Classification with Python AutoML"
description: "Train a Titanic classifier with MLJAR AutoML 1.4.0, keep shared tickets together, evaluate held-out passengers, and explore the model report."
social:
  cards_layout: default/variant
---

# Classify Titanic passengers

Learn to compare classification models, read an AutoML report, and reload a saved
model. This example uses **published MLJAR AutoML 1.4.0**, standard CPU models,
two CPU threads, and a 120-second training budget. It does not need a GPU.

## Use known labels

The example downloads a pinned copy of the **891-row labeled Titanic training
file**. `Survived` is the target: 0 means the passenger did not survive; 1 means
the passenger survived. There are 342 survivors in this file.

We checked all 891 labels and the seven input columns against a pinned copy in
Seaborn's dataset repository. The script verifies the source file's SHA-256 on
every run. See the [dataset review](../assets/titanic/dataset-review.md) for the
sources, checksums, and limitations.

Seven inputs keep the example small:

| Input | Meaning |
| --- | --- |
| `Pclass` | Ticket class, treated as a category |
| `Sex` | Sex recorded in the source dataset |
| `Age` | Age in years; some values are missing |
| `SibSp` | Siblings and spouses aboard |
| `Parch` | Parents and children aboard |
| `Fare` | Recorded ticket fare |
| `Embarked` | Embarkation port; some values are missing |

`PassengerId`, `Name`, and `Cabin` are excluded. `Ticket` is used only to define
groups for splitting; it is not a predictor. AutoML fits missing-value handling
and categorical encoding within the training folds.

This tutorial evaluates a held-out portion of that labeled file. Its scores are
**not a Kaggle competition score**. No separately hosted `test_with_Survived.csv`
is used.

## Keep shared tickets together

Passengers can share a ticket. We keep a ticket group entirely on one side of
each split so it cannot appear in both training and evaluation.

1. Take the first of five fixed, stratified group splits as the final test set:
   **712 training rows and 179 test rows**.
2. Within the training rows, create **three stratified, ticket-grouped CV folds**
   for comparing models and constructing the ensemble.
3. Evaluate the selected model once on the untouched test passengers.

The grouping aims to preserve class proportions, but a group is never split to
achieve an exact percentage. The split uses seed 42 and is saved in `splits.json`.
Tickets are only a proxy for travel groups: relatives with different tickets
can still be on opposite sides. This is a historical teaching dataset, not an
evaluation of predictions for another voyage or of causal effects.

`Explain` normally uses an automatic 75%/25% training/validation split. Here we
explicitly supply three custom CV splits to preserve ticket groups. This is
ordinary grouped CV, not nested validation. Models select boosting iterations
and other settings using training validation; the final test labels stay outside
that process.

## Run the example

Install into your Python environment:

```bash
python -m pip install "mljar-supervised==1.4.0"
```

Download the [standalone script](../assets/titanic/binary_classifier_Titanic.py)
and run it in a new output directory:

```bash
python binary_classifier_Titanic.py --output AutoML_Titanic
```

Or download the [complete notebook](../assets/titanic/Titanic.ipynb), install
Jupyter with `python -m pip install jupyterlab`, and run its cells in order.
Both downloads include the dataset loader, evaluation, and reload check.
The CSV download is about 61 kB; package installation is a separate, larger download.

The script prepares the splits above, then makes this training call:

<!-- titanic-code:start -->
```python
automl = AutoML(
    results_path=str(output / 'automl'),
    mode='Explain',
    algorithms=['Baseline', 'Decision Tree', 'Linear', 'LightGBM'],
    ml_task='binary_classification',
    eval_metric='logloss',
    validation_strategy={'validation_type': 'custom'},
    total_time_limit=budget,
    n_jobs=2,
    explain_level=1,
    random_state=SEED,
)
automl.fit(X_train.copy(), y_train.copy(), cv=cv)
```
<!-- titanic-code:end -->

The algorithms are restricted to keep this a short CPU example. A constant-
probability baseline, Decision Tree, Linear model, and LightGBM are compared.
An ensemble can combine their predictions. `explain_level=1` creates available
learning curves and feature-importance information; it does not request SHAP or
model blueprints.

The budget applies to training, not the whole process. Imports, reports,
prediction, and reload add time. Use a new directory when training again. For a
completed run that only needs evaluation repeated:

```bash
python binary_classifier_Titanic.py --output AutoML_Titanic --evaluate-only
```

This loads the saved AutoML models, verifies the same split, and recomputes the
test metrics without training AutoML again.

## Recorded 1.4.0 results

<!-- titanic-results:start -->
Recorded on **2026-12-03**, using published **1.4.0** and Python **3.11.10**, outside the source checkout's import path.

| Held-out measure | Baseline | AutoML |
| --- | ---: | ---: |
| Log loss ↓ | 0.66669 | 0.40258 |
| AUC ↑ | 0.50000 | 0.88050 |
| Accuracy at 0.5 ↑ | 61.45% | 83.24% |
| Precision at 0.5 ↑ | 0.00% | 80.95% |
| Recall at 0.5 ↑ | 0.00% | 73.91% |

At 0.5, the model correctly classified **149 of 179 passengers**. It predicted non-survival for **18 survivors**, and survival for **12 non-survivors**.

AutoML selected **Ensemble**, with validation log loss **0.44944**. Its weights are **58.33% `3_Linear`**, **41.67% `4_Default_LightGBM`**.

Time in `fit()`: **34.5 s**. Total process time: **42.6 s**. Sampled peak combined RSS: **1.41 GiB**. Measured on an Intel Core i9-10980XE Linux server with about 251 GiB host RAM, using two CPU threads. Total time includes startup and reload, with the CSV cached; installation and download are excluded. RSS was sampled every 0.1 seconds and may double-count shared pages or miss short peaks. These are server measurements, not laptop requirements.

Probabilities reproduced exactly after reload. The saved source rows, ticket-group separation, fold scores, ensemble blend and test metrics passed the audit. [Measurement record](../assets/titanic/evidence.json) · [Raw output](../assets/titanic/run-output.txt). Timings and scores may vary with dependencies and time-limited training.
<!-- titanic-results:end -->

![Baseline and AutoML confusion matrices on held-out Titanic passengers at threshold 0.5.](../assets/titanic/confusion-matrix.png)

Rows are actual outcomes; columns are predictions. The baseline uses the survivor
fraction from the training set as its constant probability. At 0.5 it predicts
no survivors, so its precision is reported as zero by convention.

Log loss evaluates probabilities, with lower values better. AUC measures ranking,
with higher values better. Accuracy, precision, and recall here use a threshold
of **0.5 fixed before testing**. The report's validation metrics can use other
thresholds; `predict()` uses a saved validation threshold. To reproduce this
example's labels, threshold `predict_proba()` at 0.5 as shown below.

These are results from one fixed split, not an uncertainty estimate. Use training
validation to explore changes; do not choose models or thresholds from these
test results.

## Read the report

Open `AutoML_Titanic/automl/README.html` in a browser, or
[explore the recorded interactive report](../assets/titanic/report.html).

![Titanic validation leaderboard from the recorded 1.4.0 run.](../assets/titanic/leaderboard.png)

The leaderboard shows **validation log loss**, averaged over the three CV folds.
It is not the held-out test score above. Click any model row to inspect that
model; the selected ensemble lists its members and weights.

<!-- titanic-model:start -->
The screenshot below opens **`3_Linear`**, the Linear member of the ensemble. Its model page shows the training settings and custom validation. The ensemble combines this model’s probabilities with LightGBM’s.
<!-- titanic-model:end -->

![Individual model settings and validation details in the Titanic report.](../assets/titanic/model.png)

Further down, inspect learning curves and available explanations. Feature
importance describes what this fitted model relies on, not what caused an
outcome. [Screenshot provenance](../assets/titanic/media-evidence.json).

## Predict and reload

Keep the entire `automl` directory, including the ensemble's member models.
The script writes `new_passengers.csv` containing three held-out examples with
labels removed. In a separate Python session:

```python
import pandas as pd
from supervised import AutoML

model = AutoML(results_path="AutoML_Titanic/automl")
passengers = pd.read_csv("AutoML_Titanic/new_passengers.csv")
probabilities = model.predict_proba(passengers)[:, 1]
labels = (probabilities >= 0.5).astype(int)
print(probabilities)
print(labels)
```

New input data must have the same seven columns. In this example `Pclass` has
already been mapped to `First`, `Second`, or `Third`; use the same mapping for
other inputs. Do not include the outcome column when predicting.

The script verifies probabilities after reloading in a fresh Python process.
It saves test predictions in `test_predictions.csv`, metrics in `summary.json`,
and source-row/CV indices in `splits.json`.

Next, explore [custom validation](../features/custom-validation.md),
[reading reports](../features/reports.md), or [customer churn](customer-churn.md).
