---
title: "Supported Machine Learning Algorithms"
description: "Explore MLJAR AutoML algorithms and configure fixed model parameters, including tree models, neural networks, and tabular foundation models."
---
# Algorithms

MLJAR AutoML compares machine learning algorithms for tabular classification
and regression. Use the `algorithms` argument to choose models and `custom_params`
to fix supported settings. Your [AutoML mode](modes.md) and installed optional
dependencies determine which algorithms are available.

With `algorithms="auto"` (the default), Compete mode skips the scikit-learn
`"Neural Network"` algorithm when RealMLP or TabM is enabled. It keeps
`"Neural Network"` if neither is available after dependency, sample-weight, and
native compatibility checks. Explicit algorithm lists keep all requested
algorithms, subject to their usual compatibility requirements; for example,
`algorithms=["Neural Network", "RealMLP", "TabM"]` selects all three.

Compete mode does not select kNN automatically. To use it, include
`"Nearest Neighbors"` in an explicit `algorithms` list.

## Fixed custom parameters

Use `custom_params` to keep selected parameters fixed during default training,
random search and hill climbing:

```python
automl = AutoML(
    mode="Compete",
    algorithms=["Random Forest", "RealMLP"],
    custom_params={
        "random_forest": {"max_depth": 3},
        "realmlp": {"device": "auto", "hidden_width": 64},
    },
)
```

Keys in `custom_params` are case-insensitive; spaces, underscores and hyphens are
ignored. Values are fixed overrides, not lists of search candidates. Existing
algorithms accept parameters from their registered search/default configuration;
[RealMLP](realmlp.md), [TabM mini](tabm.md), and [Kumo/TabICLv2](sdm.md)
also accept their documented training, inference, and memory controls.
Unknown names and parameters are rejected. AutoML owns the task, metric, class
count and CPU thread settings. Custom overrides are saved with the run, do not
select algorithms automatically, and currently cannot be combined with Optuna
mode. RealMLP requires the optional `[realmlp]` or `[all]` installation extra.

The settings below are starting configurations in **1.4.0**, not a list of
all candidates or every backend option. AutoML chooses task-specific objectives,
preprocessing and training limits. Tuning can change unfixed settings, subject
to the time budget. See the [API reference](../api.md) for supported metrics.

## Baseline

For classification, scikit-learn's `DummyClassifier` predicts training class
frequencies (`strategy="prior"`). For regression, `DummyRegressor` predicts the
training target mean. Baseline has no tuning parameters.

## Decision Tree

Uses scikit-learn's decision tree classifier or regressor. The starting depth is
3; classification uses Gini impurity and regression uses squared error.

## Linear

Uses scikit-learn's logistic regression for classification and linear regression
for regression. These models provide a simple reference and coefficient reports.

## Random Forest

Uses scikit-learn's random forest classifier or regressor. Starting settings:
`max_depth=4`, `max_features=0.9`, `min_samples_split=30`. Classification uses
Gini impurity; regression uses squared error.

## Extra Trees

Uses scikit-learn's extremely randomized trees. The starting depth, feature
fraction and minimum split size match Random Forest above.

## Xgboost

Uses XGBoost. Starting settings: `eta=0.075`, `max_depth=6`,
`min_child_weight=1`, `subsample=1.0`, `colsample_bytree=1.0`.
The objective follows the task: binary logistic, multiclass probabilities or
squared-error regression.

## CatBoost

Uses CatBoost. Starting settings: `learning_rate=0.1`, `depth=6`, `rsm=1`.
The loss follows the task: Logloss, MultiClass or RMSE.

## LightGBM

Uses LightGBM. Starting settings: `learning_rate=0.05`, `num_leaves=63`,
`feature_fraction=0.9`, `bagging_fraction=0.9`, `min_data_in_leaf=10`.
The objective follows the classification or regression task.

## Shared boosting-round selection

With ordinary cross-validation, XGBoost, LightGBM and CatBoost select one
boosting-round count for all folds of each model configuration.
This applies to classification and regression, including repeated validation.
A single validation split and standalone algorithm fits retain their existing
local early stopping.

Each fold trains continuously with validation checkpoints every **10 rounds**
and **300 rounds of patience**, subject to round and time limits. Round 1 is
also a candidate so very short runs and boosters that exhaust possible splits
can participate. The full booster, including patience rounds, is retained until
all folds finish. Only checkpoints available in every fold are considered;
shorter folds are not extended. Selection optimizes the **mean of the fold
scores**, with the smaller count winning exact ties.

After selection, every fold model is reduced to the selected prefix. OOF
predictions, validation scores, thresholds, reports and subsequent ensembles
use that same prefix. `shared_boosting.json` and `shared_boosting_scores.csv`
record the stopping counts and selection curve. Model reports and the
leaderboard use the **mean fold score** for selection. The pooled score remains
in the shared boosting report as a diagnostic.

For ordinary CV, `metric_value` is the arithmetic mean of the
validation scores from every fold and repeat. Each fold has equal weight;
sample weights, when provided, apply within each fold. Ensemble selection
combines candidate predictions separately within each fold, then averages the
fold scores in the same way. Predictions averaged across repeats are still
available for stacking and additional reports, but do not determine the
selection score. Individual fold predictions are saved in
`predictions_validation_folds.csv` so this also works after reloading.

### Nested validation

In automatic Compete validation below 20,000 training rows, round selection
happens separately inside each outer fold, using only its evaluated inner split.
Each booster is then refitted on the full outer training partition for that
selected number of rounds, without early stopping on outer labels. Different
outer folds can select different round counts.

Nested candidates retain their mean inner score internally for tuning.
HTML reports and the saved `leaderboard.csv` show the mean outer-fold score.
The Python `get_leaderboard()` method uses internal scores by default;
`get_leaderboard(original_metric_values=True, for_report=True)` returns the
report scores.
Ensemble construction combines held-out outer predictions and optimizes the
mean of the outer-fold scores, not the pooled score. For new data, classic
models average the outer refits. See [validation and inference](modes.md#automatic-validation-in-compete).

Counts refer to boosting rounds, which may contain multiple trees for
multiclass models. XGBoost's zero-based `best_iteration` is stored as the count
minus one; prediction uses the exclusive endpoint equal to the count.

Training retains one fold's booster and data at a time. Validation checkpoint
predictions are temporarily stored on disk and removed after completion or
failure. Their size scales with rows, checkpoints and prediction columns;
this does not make the underlying training algorithms out-of-core. Training
curve logs contain checkpoint validation scores; training scores are not
recomputed at every checkpoint. Shared selection is a validation tuning
procedure and does not guarantee better performance on unseen data.

## Neural Network

Uses scikit-learn's `MLPClassifier` or `MLPRegressor`, trained through repeated
`partial_fit` calls. It does not use Keras or TensorFlow. The starting network
has hidden layers of 32 and 16 units and learning rate 0.05.

For explicit `n_jobs` limits, AutoML limits BLAS threads during fitting and
prediction. `n_jobs=-1` preserves the numerical libraries' existing settings.
These limits are process-wide while the operation runs.

## RealMLP

An optional PyTorch model trained from scratch. Starts with two hidden layers
of 64 units, dropout 0.15 and weight decay 0.02. The learning rate is 0.04 for
classification and 0.2 for regression. See [RealMLP](realmlp.md) for installation,
epoch selection and CPU/GPU resource controls.

## TabM

An optional PyTorch model trained from scratch, using the TabM mini architecture.
Starts with two blocks of 128 units, `tabm_k=32`, learning rate 0.002, dropout
0.1 and weight decay 0.0003. See [TabM mini](tabm.md) for training and memory controls.

## Nearest Neighbor

Select this algorithm with `algorithms=["Nearest Neighbors"]`. It uses
scikit-learn's nearest-neighbor classifier or regressor, starting with five
neighbors and uniform weights.

By default, it fits on at most 1,000 training-fold rows. Regression uses a random
subset; classification uses stratified sampling with a fallback that retains
at least one row per class. Sampling is without replacement and never uses
validation rows. A cap too small to retain every class, or fewer sampled rows
than neighbors, causes a clear error.

## Kumo

An optional pretrained tabular foundation model. The ordered search starts with
**Large, 16 estimators**, then tries **Medium, 8** and **Small, 8** when tuning
stages and budget allow. Smaller sizes are separate candidates even if Large
fits. Estimator counts are capped at 16; there is no random estimator or precision
sweep. See [Kumo and TabICLv2](sdm.md) for full-context inference, limits and overrides.

## TabICLv2

An optional pretrained tabular foundation model. The default uses **8 estimators**
and does not sweep estimator counts. Both foundation models use FP16 on CUDA
and FP32 on CPU unless a supported explicit override applies. See the
[model guide](sdm.md) and [installation instructions](../install.md#kumo-and-tabiclv2-on-cpu-or-nvidia-gpu).

## Stacked Algorithm

Stacking trains another model using earlier models' out-of-fold predictions as
additional features. It requires eligible ordinary, non-repeated K-fold
validation. Automatic nested validation disables stacking. For classification,
stacking is also disabled when the smallest class has less than 15% of rows.
See [stacking and ensembles](stacking-ensemble.md) for eligibility and input limits.

## Ensemble

A greedy ensemble combines saved candidate predictions for up to **30 rounds**.
It optimizes the **mean validation-fold score** (mean outer-fold score under
nested validation). A new member must improve relative validation error by
at least **1%**; existing members can receive additional weight without that
threshold. These rules apply to both small and large datasets. New runs have
no per-family ensemble cap. See [ensemble selection](stacking-ensemble.md) for
the error scale and tie handling.

## Release reference

These defaults were checked against the published 1.4.0 wheel and its
[algorithm implementations](https://github.com/mljar/mljar-supervised/tree/41e3aa70c45c7f927fe68b11311ab72c0d718c62/supervised/algorithms).
The [ordered foundation-model search](https://github.com/mljar/mljar-supervised/blob/41e3aa70c45c7f927fe68b11311ab72c0d718c62/supervised/tuner/sdm_search.py)
controls Kumo and TabICLv2 candidates; their generic parameter registry alone
does not describe that search. Saved model reports show the settings actually used.
