---
title: "Python API Reference"
description: "Explore the MLJAR AutoML Python API for training, prediction, validation, evaluation metrics, model reports, fairness, and prediction apps."
social:
  cards_layout: default/variant
---

# API documentation

Use the `AutoML` Python class to configure training, fit models, make predictions,
and generate reports or prediction apps. For a complete workflow before exploring
individual parameters, start with the [Python tutorials](examples.md).

If you are looking for how trained models are stored and reloaded, see [Save and Load models](features/save-and-load-models.md).
If you need a user-defined evaluation function, see [Custom eval metric](features/custom-eval-metric.md).

## Repeated K-fold validation

Set `repeats` in `validation_strategy` to the total number of times to run
K-fold validation. For example, this classification setup uses three different
partitions of the training data, each with five folds, for 15 train/validation
splits per configuration.

```python
from supervised import AutoML

automl = AutoML(
    validation_strategy={
        "validation_type": "kfold",
        "k_folds": 5,
        "repeats": 3,
        "shuffle": True,
        "stratify": True,
        "random_seed": 123,
    }
)
```

The first repeat uses seed 123, the second 124 and the third 125. With
`shuffle=False`, the validator warns and runs just one pass because the
partitions would be identical. Omit `repeats` for a single pass. Specifying
the key also disables model stacking and `boost_on_errors`.

## F1 metrics and classification scoring

Use `eval_metric="f1_macro"` to give each class equal importance during early
stopping, tuning, model selection, and ensemble selection:

```python
from supervised import AutoML

automl = AutoML(ml_task="multiclass_classification", eval_metric="f1_macro")
automl.fit(X_train, y_train)
```

| Metric | Averaging |
| --- | --- |
| `f1` | Positive-class F1 for binary classification; micro F1 for multiclass classification. Existing behavior is preserved. |
| `f1_micro` | Aggregate true positives, false positives, and false negatives across classes. |
| `f1_macro` | Mean of per-class F1 scores, with equal weight for each class. |
| `f1_weighted` | Mean of per-class F1 scores, weighted by class support. |

Micro F1 equals accuracy for single-label classification. Macro F1 can reveal poor
performance on minority classes even when accuracy is high. Explicit F1 variants
include all classes represented by the probability outputs, including classes
absent from a validation fold. Undefined per-class F1 scores contribute zero.
Sample weights are supported.

`automl.score(X_test, y_test)` returns accuracy for classification and R² for
regression, following scikit-learn conventions. It does not use `eval_metric`.
To compute macro F1 on held-out predictions:

```python
from sklearn.metrics import f1_score

predictions = automl.predict(X_test)
macro_f1 = f1_score(y_test, predictions, average="macro", zero_division=0)
```

The leaderboard and model summary identify the optimization metric. Classification
reports also show auxiliary metrics, including accuracy; those do not change the
selected optimization metric. See [issue #646](https://github.com/mljar/mljar-supervised/issues/646).

## Feature importance

`automl.get_feature_importance(model="best", kind="raw", X=None, y=None)` returns
a pandas DataFrame with `model`, `feature`, and `importance` columns. Select the
best model (default), an exact saved model name, or `model="all"`. Use
`kind="normalized"` for min-max scaling independently per model.

Existing permutation importance is reused. Supply evaluation `X` and `y` to
compute and save missing importance; training inputs are not retained after
`fit()`. Models without available importance contribute no rows and emit a warning.
Ensembles return weighted member summaries. See
[Retrieve feature importance](features/explain.md#retrieve-feature-importance-in-python)
for examples, aggregation rules, and computation limitations.

## `AutoML` class

::: supervised.automl.AutoML
