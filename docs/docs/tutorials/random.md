---
title: "AutoML on Random Data and Validation Noise"
description: "Run a seeded MLJAR AutoML 1.4.0 experiment with an independent test set. See why validation gains on random data do not establish predictive signal."
social:
  cards_layout: default/variant
---

# Can AutoML find a pattern in random data?

A model can earn a promising validation score even when its inputs have no
relationship to the answer. Trying several models and choosing the best gives
chance fluctuations a chance to win, too.

This example generates independent random features and binary labels, trains
AutoML, and checks its selected model on a separate test set. The seeds and
settings are fixed before training. We report the run as measured, without
searching for a more convincing seed.

## Run the example

Install into a fresh environment using [the installation guide](../install.md):

```bash
python -m pip install "mljar-supervised==1.4.0"
python binary_classifier_random.py --output AutoML_Random
```

Download the [complete Python script](../assets/random/binary_classifier_random.py)
or [self-contained notebook](../assets/random/Random_Data.ipynb). The script
uses two CPU threads, no GPU, and a 120-second training budget. Imports,
reporting and test evaluation add time. Use a new output directory for a new run.

## Keep testing separate from selection

There are ten numeric features, independently drawn from a uniform distribution.
Each label is independently drawn as 0 or 1 with equal probability. There is no
predictive signal in the data-generating process.

| Data | Rows | Purpose |
| --- | ---: | --- |
| Fitting | 750 | Fit candidate models |
| Validation | 250 | Choose models, stopping points and ensemble weights |
| Independent test | 5,000 | Evaluate the selected model after training |

The first two groups come from 1,000 development rows generated with seed 42.
AutoML makes one shuffled, stratified 75%/25% split. The test data use a separate
seed, 43, and are generated only after AutoML has selected its model. Test labels
are never passed to `fit()` or used to change the configuration.

This is ordinary split validation in **Explain** mode, not nested CV. A larger
test set makes chance performance easier to see; it does not help training.
These are synthetic rows, so generating more does not require collecting data.

<!-- random-code:start -->
The main training step below comes from the full script:

```python
X, y = random_data(1000, DEVELOPMENT_SEED)

automl = AutoML(
    results_path=str(output / 'automl'),
    mode='Explain',
    algorithms=['Baseline', 'Decision Tree', 'Linear', 'LightGBM'],
    ml_task='binary_classification',
    eval_metric='auc',
    validation_strategy={'validation_type': 'split', 'train_ratio': 0.75,
                         'shuffle': True, 'stratify': True, 'random_seed': 42},
    total_time_limit=120,
    n_jobs=2,
    explain_level=1,
    golden_features=False,
    features_selection=False,
    random_state=42,
)
automl.fit(X.copy(), y.copy())
```
<!-- random-code:end -->

AUC measures how well predictions rank positive examples above negative ones.
Higher is better; chance ranking has an expected AUC of **0.5**. AutoML chooses
by validation AUC in this example. The additional test log loss measures the
quality of the predicted probabilities; lower is better.

## What happened in this run?

<!-- random-results:start -->
Recorded on **2026-12-03**, with published **MLJAR AutoML 1.4.0**, Python **3.11.10**, and two CPU threads on Linux.

| Model | Validation AUC ↑ |
| --- | ---: |
| 1_Baseline | 0.50000 |
| 2_DecisionTree | 0.54526 |
| 3_Linear | 0.48486 |
| 4_Default_LightGBM | 0.56197 |
| Ensemble **(selected)** | 0.58322 |

The independent test set is evaluated only after selection:

| Model | Test AUC ↑ | Test log loss ↓ |
| --- | ---: | ---: |
| Constant baseline | 0.50000 | 0.69308 |
| Selected Ensemble | 0.51319 | 0.71026 |

Ensemble weights: **65.22% `2_DecisionTree`**, **34.78% `4_Default_LightGBM`**.

Time inside `fit()`: **23.2 seconds** on an Intel Core i9-10980XE server, using two CPU threads. This excludes interpreter startup, test evaluation and reload; timings and scores can vary with dependencies and time-limited training. Training completed once. An evaluation path correction was recovered using the saved models, without retraining.

The saved splits, every validation AUC, ensemble blend, test metrics and fresh-process reload passed the audit. [Measurement record](../assets/random/evidence.json) · [Training output](../assets/random/run-output.txt) · [Evaluation output](../assets/random/evaluation-output.txt).
<!-- random-results:end -->

![Measured validation AUC for all candidates and independent test AUC for the selected model and baseline](../assets/random/validation-vs-test.png)

The dashed line marks chance AUC. The left panel is used for model selection;
the right panel evaluates the selected ensemble, without choosing a different
model from the test results. Validation and test contain different rows and
have different sample sizes.

The constant baseline uses the positive-label fraction from the same **750
fitting rows** as AutoML's Baseline candidate. Its constant probabilities give
AUC 0.5. Predicting exactly 0.5 for every row would give log loss about 0.69315;
the fitted baseline can differ slightly.

The ensemble gained validation AUC by combining Decision Tree and LightGBM,
but its test AUC stayed close to chance. Its test log loss was worse than the
constant baseline. A nonzero feature importance or a validation gain does not
establish a useful relationship. Here we know there is no signal because we
constructed the inputs and labels independently.

A single test result is still an estimate, not proof about arbitrary real data.
There is no universal percentage improvement that establishes useful signal.
Keep the final test set separate, compare against an appropriate baseline, and
consider uncertainty and the practical value of a difference. Repeatedly
changing a model after seeing its test score turns that test set into another
validation set.

## Read the report

Open `AutoML_Random/automl/README.html`. Its leaderboard contains **validation**
scores, not the independent test scores. Click a model row for its settings and
explanations, or the ensemble row for members and weights.

[Open the recorded report](../assets/random/report.html)

![Actual MLJAR AutoML 1.4.0 validation report for this random-data run](../assets/random/run-report.png)

The script also saves `summary.json`, `test_predictions.csv`, the measured
comparison plot and a reload check. Keep the whole `automl` directory for
inference. To repeat evaluation of the same completed run without fitting:

```bash
python binary_classifier_random.py --output AutoML_Random --evaluate-only
```

This reproduces the same test data, not a new independent evaluation. Do not
use it to tune settings against the held-out results.

## Earlier experiment

The previous tutorial compared 1k, 5k and 10k rows using an unseeded experiment.
Its tables and plots remain in the
[pinned historical archive](https://github.com/mljar/mljar-examples/tree/3035b1e39208e71efa979b002b044e923a82bc40/Random_Data).
Those results are separate from the measured 1.4.0 run above.
