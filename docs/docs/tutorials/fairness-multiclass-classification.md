# Multiclass classification with fairness checks

This example uses the [UCI Drug consumption dataset](https://archive.ics.uci.edu/dataset/373/drug-consumption-quantified)
to predict reported Cannabis-use recency in three categories:

| Source labels | Tutorial target |
| --- | --- |
| CL0 | `never_used` |
| CL1–CL2 | `not_in_last_year` |
| CL3–CL6 | `used_in_last_year` |

It uses all 1,885 source rows, with 377 reserved for testing. Predictors are the
source's quantified demographic and personality measurements, excluding `gender`
and the respondent ID. Other drug-use outcomes are excluded. The numerical
encodings are kept as published, rather than interpreted as raw ages or years of
education.

The recorded gender codes are mapped to Female (0.48246) and Male (-0.48246) for
group comparisons. The train/test split preserves target-and-group proportions.
These source categories describe this dataset; they are not a complete account
of gender or a justification for screening individuals.

## What the fairness metric measures

For each target class, `demographic_parity_ratio` compares how often each gender
group is predicted to belong to that class:

```text
class selection rate = predictions of that class / rows in a group
class ratio = smallest group rate / largest group rate
```

Every class is evaluated separately, as one class versus the rest. The validation
fairness check requires every class's rounded ratio to be strictly **greater than
0.8**. Similar overall accuracy can hide different class-level disparities, so
inspect each ratio. Predictions use the most probable class; there is no binary
0.5 threshold. A class predicted for nobody has an undefined ratio.

## Run the example

Install into your Python environment:

```bash
python -m pip install "mljar-supervised==1.4.0"
```

Download the [standalone script](../assets/fairness-multiclass/multi_class_drug_fairness.py) or
[notebook](../assets/fairness-multiclass/multi_class_drug_fairness.ipynb). The script includes dataset loading,
evaluation, and reproducibility checks. Run it with a new output directory:

```bash
python multi_class_drug_fairness.py --output AutoML_fairness_multiclass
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
Recorded on 2026-12-03 with published **1.4.0**, Python 3.11.10, Linux, two CPU threads. There were **1,508 training rows**, **377 held-out rows**, and **11 input columns**.

Selected model: **`1_Linear_SampleWeigthing_Update_3`**.

| Measure | Validation | Held-out test |
| --- | ---: | ---: |
| Log loss ↓ | 0.74625 | 0.76374 |
| Ratio: `never_used` | 0.5709 | 0.5444 |
| Ratio: `not_in_last_year` | 0.9975 | 0.6288 |
| Ratio: `used_in_last_year` | 0.7551 | 0.7529 |
| All configured ratios > 0.8 | Fail | Fail |

**No candidate passed every validation fairness check in this run.** AutoML still returned a model; this is not a successful fairness constraint result.

Held-out accuracy is **63.93%**. The report includes a separate comparison for each of the three classes.

### Group sizes and outcomes

| Group / predicted class | CV rows | CV selection rate | Test rows | Test selection rate |
| --- | ---: | ---: | ---: | ---: |
| Female / `never_used` | 753 | 41.30% | 189 | 38.10% |
| Female / `not_in_last_year` | 753 | 3.98% | 189 | 4.23% |
| Female / `used_in_last_year` | 753 | 54.71% | 189 | 57.67% |
| Male / `never_used` | 755 | 23.58% | 188 | 20.74% |
| Male / `not_in_last_year` | 755 | 3.97% | 188 | 2.66% |
| Male / `used_in_last_year` | 755 | 72.45% | 188 | 76.60% |

`fit()` took **123.0 s**; the original process took **131.3 s**, including imports, reporting and reload. Sampled combined process RSS peaked at **1.68 GiB**. The host was an Intel Core i9-10980XE Linux server with about 251 GiB RAM. These are server measurements, not laptop requirements. RSS was sampled every 0.1 seconds, may double-count shared pages, and may miss short peaks. Package installation and the UCI CSV download are excluded. The training budget is not a strict whole-process time limit.

This example passed source-row, fold, metric and fresh-process reload checks. See the [evidence](../assets/fairness-multiclass/evidence.json), [training log](../assets/fairness-multiclass/training-log.txt), and [final evaluation](../assets/fairness-multiclass/evaluation-log.txt). Scores can vary with dependencies and time-limited candidate completion.
<!-- fairness-results:end -->

<!-- fairness-media:start -->
### Validation report

![Selected model's validation group comparison](../assets/fairness-multiclass/section.png)

The report's “fair”/“unfair” labels refer only to its configured validation check.
This image shows the `never_used` class; the report contains all three classes.
[Open the full interactive report](../assets/fairness-multiclass/report.html) to inspect
all candidates and metrics. Wide tables scroll horizontally.
[Capture provenance](../assets/fairness-multiclass/media-evidence.json).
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
