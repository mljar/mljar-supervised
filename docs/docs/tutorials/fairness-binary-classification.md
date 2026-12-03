# Binary classification with fairness checks

This example predicts whether annual income exceeds $50,000 using the
[UCI Adult dataset](https://archive.ics.uci.edu/dataset/2/adult). It compares the
rate of positive predictions across the dataset's recorded `sex` groups.

We take a deterministic 6,000-row sample from the 48,842-row source, then reserve
1,200 rows for testing. Both splits preserve the combination of target and group.
The source's trailing periods in income labels are normalized before encoding
`>50K` as 1. Missing `?` values are treated as missing data.

The model excludes `sex` and the census sampling weight `fnlwgt`. Results are
row-weighted, not population-weighted census estimates. Removing `sex` does not
remove information about it from the other columns.

## What the fairness metric measures

With no privileged groups specified, `demographic_parity_ratio` is:

```text
selection rate = positive predictions / rows in a group
ratio = smallest group selection rate / largest group selection rate
```

The configured threshold is **0.8**. In 1.4.0, the rounded ratio must be strictly
**greater than** the threshold to pass. If every group has zero positive
predictions, the ratio is undefined.

Binary labels use AutoML's saved threshold, selected on validation data. The
held-out check uses `predict()`, so it applies that same threshold; it does not
pick a new one from test labels. Log loss and AUC use probabilities instead.

## Run the example

Install into your Python environment:

```bash
python -m pip install "mljar-supervised==1.4.0"
```

Download the [standalone script](../assets/fairness-binary/binary_classifier_adult_fairness.py) or
[notebook](../assets/fairness-binary/binary_classifier_adult_fairness.ipynb). The script includes dataset loading,
evaluation, and reproducibility checks. Run it with a new output directory:

```bash
python binary_classifier_adult_fairness.py --output AutoML_fairness_binary
```

The notebook contains the same code. Run its cells in order. Downloaded UCI CSVs
are checked against a pinned SHA-256; a changed file causes an error instead of
silently changing the tutorial data.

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

For classification, 1.4.0 rounds group selection rates to four decimal places
before dividing, and rounds the resulting ratio to four places. The test check
uses the same convention.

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
    eval_metric='logloss',
    fairness_metric='demographic_parity_ratio',
    fairness_threshold=0.8,
    random_state=42,
)
automl.fit(X_train.copy(), y_train.copy(), sensitive_features=S_train.copy())
```
<!-- fairness-code:end -->

## Recorded 1.4.0 run

<!-- fairness-results:start -->
Recorded on 2026-12-03 with published **1.4.0**, Python 3.11.10, Linux, two CPU threads. There were **4,800 training rows**, **1,200 held-out rows**, and **12 input columns**.

Selected model: **`1_Linear_SampleWeigthing_Update_1`**.

| Measure | Validation | Held-out test |
| --- | ---: | ---: |
| Log loss ↓ | 0.41998 | 0.41122 |
| Positive-prediction ratio | 0.8513 | 0.7836 |
| All configured ratios > 0.8 | Pass | Fail |

**The selected model passed on validation and failed on the held-out test set.** The screenshot below describes validation only.

The saved classification threshold is **0.555944**. Held-out AUC is **0.81881**; accuracy is **81.75%**.

This selection can have worse log loss than a candidate that fails the fairness check: predictive performance is compared within the eligible set.

### Group sizes and outcomes

| Group | CV rows | CV selection rate | Test rows | Test selection rate |
| --- | ---: | ---: | ---: | ---: |
| Female | 1,592 | 11.62% | 397 | 10.83% |
| Male | 3,208 | 13.65% | 803 | 13.82% |

`fit()` took **123.4 s**; the original process took **132.9 s**, including imports, reporting and reload. Sampled combined process RSS peaked at **1.61 GiB**. The host was an Intel Core i9-10980XE Linux server with about 251 GiB RAM. These are server measurements, not laptop requirements. RSS was sampled every 0.1 seconds, may double-count shared pages, and may miss short peaks. Package installation and the UCI CSV download are excluded. The training budget is not a strict whole-process time limit.

This example passed source-row, fold, metric and fresh-process reload checks. See the [evidence](../assets/fairness-binary/evidence.json), [training log](../assets/fairness-binary/training-log.txt), and [final evaluation](../assets/fairness-binary/evaluation-log.txt). Scores can vary with dependencies and time-limited candidate completion.
<!-- fairness-results:end -->

<!-- fairness-media:start -->
### Validation report

![Selected model's validation group comparison](../assets/fairness-binary/section.png)

The report's “fair”/“unfair” labels refer only to its configured validation check.

[Open the full interactive report](../assets/fairness-binary/report.html) to inspect
all candidates and metrics. Wide tables scroll horizontally.
[Capture provenance](../assets/fairness-binary/media-evidence.json).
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

Dataset attribution: UCI Machine Learning Repository, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The source snapshot is unchanged; target/group labels are transformed in memory as described above.
