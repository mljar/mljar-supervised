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

### F-beta metrics

Use the `f2` and `f0.5` metric families for imbalanced classification. F2 weights
recall higher than precision, while F0.5 weights precision higher than recall.
Each family is available as `f2`/`f0.5` (positive-class for binary classification,
micro for multiclass), `_micro`, `_macro`, and `_weighted`:

```python
from supervised import AutoML

automl = AutoML(ml_task="binary_classification", eval_metric="f2")
automl.fit(X_train, y_train)
```

| Metric | Averaging |
| --- | --- |
| `f2`, `f0.5` | Positive-class F-beta for binary classification; micro F-beta for multiclass classification. |
| `f2_micro`, `f0.5_micro` | Aggregate true positives, false positives, and false negatives across classes. |
| `f2_macro`, `f0.5_macro` | Mean of per-class F-beta scores, with equal weight for each class. |
| `f2_weighted`, `f0.5_weighted` | Mean of per-class F-beta scores, weighted by class support. |

F-beta metrics use the same class handling, zero-division behavior, and sample
weight support as F1. The default `f2`/`f0.5` follows the input shape, preserving
F1's existing binary and multiclass conventions.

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
