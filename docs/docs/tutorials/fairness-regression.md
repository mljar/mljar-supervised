# Regression with group error comparisons

This example predicts median house value with California Housing. It compares
errors across **geographic groups**, using a fixed boundary: latitude at least
37° is `North`; below 37° is `South`. The boundary is defined before inspecting
target values. This demonstrates the fairness API's group-loss calculation; it
is **not a demographic fairness assessment**.

We use a deterministic sample of 5,000 rows and reserve 1,000 for testing, keeping
the geographic group proportions. All eight original predictors are retained,
including latitude. The group label itself is not added as a predictor.
The target is converted from units of $100,000 to US dollars. Scikit-learn
[downloads and caches California Housing](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.fetch_california_housing.html)
on first use.

This replaces the previous Boston Housing example and its training-row
evaluation. The results are from a different dataset and are not comparable to
the old screenshot.

## What the fairness metric measures

The example sets `eval_metric="mae"` and `fairness_metric="group_loss_ratio"`.
The fairness loss follows the task metric, so this is a **group MAE ratio**:

```text
MAE = mean absolute prediction error in dollars
ratio = smallest group MAE / largest group MAE
```

The rounded ratio must be strictly **greater than 0.9** to pass the configured
check. If both groups have zero error, this ratio is undefined. Always read the
errors in dollars too: two equally inaccurate groups can have a ratio of one.
MAE, not RMSE, is the optimization metric in this example.

## Run the example

Install into your Python environment:

```bash
python -m pip install "mljar-supervised==1.4.0"
```

Download the [standalone script](../assets/fairness-regression/regression_housing_fairness.py) or
[notebook](../assets/fairness-regression/regression_housing_fairness.ipynb). The script includes dataset loading,
evaluation, and reproducibility checks. Run it with a new output directory:

```bash
python regression_housing_fairness.py --output AutoML_fairness_regression
```

The notebook contains the same code. Run its cells in order. California Housing uses scikit-learn's cache. The saved evidence includes a hash
of the full loaded data frame and the source row indices in each split.

## Train and inspect the report

The example uses published **MLJAR AutoML 1.4.0**, `Explain` mode, Linear and
LightGBM, two CPU threads, and a 120-second training budget. It does not need a
GPU. Total time also includes loading data, reports, and a reload check.

Supplying `sensitive_features` with automatic validation selects **ordinary
8-fold CV**, including in `Compete` mode. This is not nested CV. Classification
folds are stratified; the fold count is reduced when the smallest class is too
small. These examples have enough rows for eight folds.

AutoML can try reweighted candidates to reduce the measured disparity, within
the time budget. It selects by predictive performance among candidates that pass
its validation fairness checks. A model can still be returned when no candidate
passes, so inspect the fairness columns rather than assuming success.

Open `automl/README.html` inside your output directory. Click a model row to see
its settings, validation scores, and group comparisons. The report uses
**validation predictions**, not the held-out test results printed by the script.

<!-- fairness-code:start -->
The complete script prepares the split first, then configures AutoML as follows:

```python
automl = AutoML(
    results_path=str(output / "automl"),
    mode="Explain",
    algorithms=["Linear", "LightGBM"],
    total_time_limit=budget,
    n_jobs=2,
    explain_level=1,
    train_ensemble=False,
    eval_metric='mae',
    fairness_metric='group_loss_ratio',
    fairness_threshold=0.9,
    random_state=42,
)
automl.fit(X_train.copy(), y_train.copy(), sensitive_features=S_train.copy())
```
<!-- fairness-code:end -->

## Recorded 1.4.0 run

<!-- fairness-results:start -->
Recorded on 2026-12-03 with published **1.4.0**, Python 3.11.10, Linux, two CPU threads. There were **4,000 training rows**, **1,000 held-out rows**, and **8 input columns**.

Selected model: **`2_Default_LightGBM`**.

| Measure | Validation | Held-out test |
| --- | ---: | ---: |
| MAE ($) ↓ | 34,471.05 | 33,621.65 |
| Group MAE ratio | 0.9749 | 0.8841 |
| All configured ratios > 0.9 | Pass | Fail |

**The selected model passed on validation and failed on the held-out test set.** The screenshot below describes validation only.

### Group sizes and outcomes

| Group | CV rows | CV MAE ($) | Test rows | Test MAE ($) |
| --- | ---: | ---: | ---: | ---: |
| North | 1,486 | 33,922.02 | 372 | 31,064.73 |
| South | 2,514 | 34,795.58 | 628 | 35,136.26 |

`fit()` took **45.0 s**; the original process took **53.0 s**, including imports, reporting and reload. Sampled combined process RSS peaked at **1.43 GiB**. The host was an Intel Core i9-10980XE Linux server with about 251 GiB RAM. These are server measurements, not laptop requirements. RSS was sampled every 0.1 seconds, may double-count shared pages, and may miss short peaks. Package installation and the cached California Housing download are excluded. The training budget is not a strict whole-process time limit.

This example passed source-row, fold, metric and fresh-process reload checks. See the [evidence](../assets/fairness-regression/evidence.json), [training log](../assets/fairness-regression/training-log.txt), and [final evaluation](../assets/fairness-regression/evaluation-log.txt). Scores can vary with dependencies and time-limited candidate completion.
<!-- fairness-results:end -->

<!-- fairness-media:start -->
### Validation report

![Selected model's validation group comparison](../assets/fairness-regression/section.png)

The report's “fair”/“unfair” labels refer only to its configured validation check.

[Open the full interactive report](../assets/fairness-regression/report.html) to inspect
all candidates and metrics. Wide tables scroll horizontally.
[Capture provenance](../assets/fairness-regression/media-evidence.json).
<!-- fairness-media:end -->

## Validation and test mean different things

The validation task score is the mean of the eight fold scores. Fairness uses
all out-of-fold predictions pooled together: each training row is predicted by a
model that did not fit that row. The same validation results are used for tuning
and selection, so they are not an independent final assessment.

The script reserves 20% of rows **before training**. After selection, it computes
the task metric and group comparisons on those untouched rows. The test results
are saved in `summary.json` and `test_predictions.csv`; they are not fed back into
AutoML. Do not select another model or threshold using this test set.

A fairness ratio near one means the chosen group quantities are similar. It does
not establish that a model is appropriate for a decision, and passing on
validation does not guarantee passing on new data. Check group sizes and absolute
performance alongside the ratio. These small examples describe one fixed split,
not uncertainty across populations.

Keep the entire `automl` directory to reload the model:

```python
from supervised import AutoML

loaded = AutoML(results_path="YOUR_OUTPUT/automl")
predictions = loaded.predict(new_rows)  # Same input columns as during training.
```

The example also checks predictions in a fresh Python process without retraining.
The sensitive group is supplied during `fit()` for fairness evaluation and tuning;
it does not need to be supplied separately to `predict()`.

See also [validation strategies](../features/custom-validation.md) and [AutoML modes](../features/modes.md).
