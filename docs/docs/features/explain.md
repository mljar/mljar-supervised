---
title: "Model Explainability and SHAP Values"
description: "Configure MLJAR AutoML explanations with feature importance, SHAP values, decision tree plots, linear coefficients, and prediction pipeline diagrams."
---
# Explainability in AutoML

There are three modes of explanations available in [`mljar-supervised`](https://github.com/mljar/mljar-supervised). The explanations are controlled by `explain_level` parameter in `AutoML` constructor.

- if `explain_level` is `0` no explanations are produced. Only learning curves are plotted.
- if `explain_level` is `1` the following explanations are produced: learning curves, importance plot (with permutation method), for decision trees produce tree plots, for linear models save coefficients.
- if `explain_level` is `2` the following explanations are produced: the same as `1` plus SHAP explanations and model blueprints.

## Model blueprints

Set `explain_level=2` to include a prediction pipeline diagram in the README of
every successfully saved model, including Baseline, ensembles, and stacked models.

```python
from supervised import AutoML

automl = AutoML(results_path="AutoML_results", explain_level=2)
automl.fit(X, y)
automl.report()
```

Each model directory contains `blueprint.svg`, the diagram, and `blueprint.json`,
its graph representation. The model's `README.md` embeds the SVG. Click the
model's row in the leaderboard to open its report and view the diagram.
No additional packages are needed for blueprint generation.

Blueprints use saved fitted preprocessing and learner metadata. They show the
transformation order, learner parameters, prediction averaging, ensemble members
and normalized weights, and stacking dependencies. Matching cross-validation fold
pipelines are grouped, while different transformations remain separate branches.
Each fold retains its own fitted preprocessing and learner. Stacking uses
out-of-fold predictions for training and fitted base-model predictions at inference.

The clickable SVG footer reads **Trained with MLJAR AutoML**. Generation does not
load the training dataset or estimator. Successfully saved models keep their
diagrams if later training is interrupted. If diagram generation fails, AutoML
issues a warning and continues training. Blueprint generation is disabled at
`explain_level=0` and `1`.

This example uses illustrative metadata to show five multiclass cross-validation
learners, with one using a different categorical encoding. Real AutoML blueprints
are generated from the fitted models in your run.

![Multiclass cross-validation blueprint](../images/blueprints/multiclass_cv.svg)

More illustrative diagrams and a regeneration script are available in
[the example gallery](https://github.com/mljar/mljar-supervised/tree/master/examples/blueprints).

## Learning curves

Learning curves show training and validation scores during fitting. For iterative
models, the vertical line marks the selected iteration. Non-iterative models
have fewer points. The example below is LightGBM from the published **1.4.0**
[California Housing run](../index.md). Its legend calls the validation partition
“test”; this is internal validation, not the separate final test set.

![LightGBM training and validation RMSE during the recorded California Housing run.](../assets/explainability/learning_curves.png)

## `Decision Tree` Visualization

The visualization of the `Decision Tree` is created if `explain_level >= 1`. The [`dtreeviz`](https://github.com/parrt/dtreeviz) is used to plot the tree.

The diagram below comes from the published **1.4.0** [Iris quickstart report](../assets/readme/iris-report/report.html).
Tree diagrams require a working Graphviz installation. Saved text rules are also
available as `learner_*_rules.txt` when extraction succeeds.

![Decision Tree splitting Iris flowers using petal measurements.](../assets/explainability/iris-tree.svg)

## `Linear` model coefficients

With `explain_level >= 1`, the report includes coefficients for linear models.
This table is from the published **1.4.0** [Titanic run](../tutorials/titanic.md).
Each learner uses a different grouped validation fold. Values describe the
preprocessed inputs, including scaling and categorical encoding; they are not
changes per original unit or causal effects.

| feature   |   Learner_1 |   Learner_2 |   Learner_3 |
|:----------|------------:|------------:|------------:|
| Fare      |    0.215973 |    0.246344 |  0.00725229 |
| Parch     |   -0.184475 |   -0.201252 |  0.0246144  |
| Embarked  |   -0.119185 |   -0.335342 | -0.0975737  |
| SibSp     |   -0.268152 |   -0.372451 | -0.338166   |
| Age       |   -0.551291 |   -0.588018 | -0.548006   |
| intercept |   -0.537187 |   -0.546873 | -0.672665   |
| Pclass    |   -0.757357 |   -0.661167 | -0.884106   |
| Sex       |   -1.20423  |   -1.26324  | -1.37579    |

## Features Importance

The features importance is computed with permutation-based method (using scikit-learn [`permutation_importance`](https://scikit-learn.org/stable/modules/generated/sklearn.inspection.permutation_importance.html)). It is available for algorithms other than `Baseline`, subject to the kNN size limit below. The importance is presented in the plot (top-25 importance features) and saved to the file `learner_*_importance.csv` for all features. It needs `explain_level >= 1`.

This plot uses the same California Housing LightGBM model as the learning curve.

![LightGBM permutation importance on California Housing validation rows.](../assets/explainability/permutation_importance.png)

### Retrieve feature importance in Python

Use `get_feature_importance()` after fitting or loading an `AutoML` model:

```python
# Importance for the best model, or for every saved model.
best_importance = automl.get_feature_importance()
all_importance = automl.get_feature_importance(model="all")

# Select an exact model name from the returned results.
model_name = all_importance["model"].iloc[0]
model_importance = automl.get_feature_importance(model=model_name)
normalized = automl.get_feature_importance(model="all", kind="normalized")
```

The returned pandas DataFrame always has these columns, including when empty:

| Column | Meaning |
| --- | --- |
| `model` | Saved model name. |
| `feature` | Feature name in the learner's preprocessed input. |
| `importance` | Raw permutation importance or its normalized value. |

Rows are sorted by decreasing importance within each model, with feature names
breaking ties. `model="all"` returns separate results for all saved models,
including those that are not loaded for prediction. It does not average different
models into a single ranking. In comparison, `report_structured()` includes a
**global ranking** based on average feature ranks across models.

**Existing importance is reused.** The method reads the learner permutation CSVs
and averages them across folds and repeats, aligning features by name. A feature
absent from a learner is excluded from that feature's fold average. SHAP CSVs are
not included. This retrieval works after reloading or moving the results directory
and does not require training or evaluation data.

**Missing importance is computed when you supply evaluation data.** This also
works when training used `explain_level=0`:

```python
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from supervised import AutoML

X, y = load_breast_cancer(return_X_y=True, as_frame=True)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)
automl = AutoML(
    results_path="AutoML_importance", algorithms=["Decision Tree"],
    explain_level=0, train_ensemble=False,
)
automl.fit(X_train, y_train)

importance = automl.get_feature_importance(X=X_test, y=y_test)

# Newly computed learner CSVs are saved, so subsequent calls reuse them.
importance_again = automl.get_feature_importance()
restored = AutoML(results_path="AutoML_importance")
importance_after_reload = restored.get_feature_importance()
```

Provide `X` in the original input format and `y` in the corresponding row order;
the method applies each learner's fitted preprocessing. Prefer held-out evaluation
data. Both arguments must be supplied together. AutoML clears its temporary
training inputs after fitting, so it cannot compute missing importance without
evaluation data. Missing or invalid learner CSVs are computed and saved without
retraining or generating SHAP plots. Existing valid CSVs are kept, even if you
supply different evaluation data. A partially cached model can therefore combine
importance from the original validation folds with importance from the supplied
evaluation data; these values need not match.

If evaluation data is unavailable, or a learner's computation fails, a warning
identifies the model and available learners are still averaged. A model with no
available importance contributes no rows. Invalid arguments and unknown model
names raise errors. Requesting missing importance for many models can take time.
For on-demand kNN computation, evaluation inputs with more than 10,000 rows are
skipped; you can supply a smaller evaluation dataset. Baseline models can return
zero importance when computed on demand, although training does not generate
importance for them.

### Raw values, normalization, and ensembles

`kind="raw"` preserves negative values. The scoring follows the existing training
explanations: an increase in log loss for classification or MSE for regression
when a feature is shuffled. Regression scores use the learner's transformed
target, if target scaling was applied. The scores do not switch to the AutoML
optimization metric. Negative values mean that shuffling improved the score on
the evaluation sample; they are not clipped to zero.

`kind="normalized"` applies `(value - minimum) / (maximum - minimum)` independently
to each model's complete vector after aggregation. A constant vector becomes all
zeros. Values lie between 0 and 1; they are not percentages and do not sum to 1.
Normalization does not make scores from different target transformations or
evaluation datasets directly comparable.

For ensembles, the method returns a **weighted summary of member importances**,
using each member's selection count as its weight. Features absent from a member
contribute zero to this weighted summary. Normalization, if requested, happens
after combining the members. If a member has no available importance, the ensemble
contributes no rows and a warning explains why. This summary is not a direct
permutation measurement of the ensemble's predictions.

Feature names describe the learner's input after preprocessing: categorical
encodings, generated features, and prediction columns used in stacking can appear.
They are not automatically mapped back to the original input columns. For stacked
models, missing importance is computed after generating the required base-model
predictions from the supplied evaluation data.

### kNN interpretation size limit

For `Nearest Neighbors` classification and regression, interpretation is skipped
when either the learner's training fold or validation fold has **more than
10,000 rows**. This avoids expensive repeated predictions for permutation
importance on large datasets. The check uses the full fold sizes, before the
internal kNN fitting subsample; it applies at both `explain_level=1` and `2`.

When both folds have at most 10,000 rows, permutation importance is available
with `explain_level >= 1`. Exactly 10,000 rows remains eligible. kNN SHAP is
unavailable at every dataset size because no kNN explainer is implemented.

A warning reports the training and validation row counts and the
10,000-row limit when interpretation is skipped. With `explain_level=0`, no
interpretation is requested and no size warning is emitted.

Training, predictions, evaluation metrics, and learning curves continue as usual.
Other algorithms' interpretation behavior is unchanged. The threshold is an
internal constant, not a public AutoML parameter.

## SHAP plots

Use `explain_level=2` to request SHAP explanations. They describe how the fitted
model uses features; they do not establish causal effects. Availability depends
on the algorithm, data size, and a working SHAP installation.

SHAP is not enabled for `Baseline`, `Neural Network`, `RealMLP`, `TabM`, `Kumo`,
`TabICLv2`, `CatBoost`, or `Nearest Neighbors`. Xgboost with `booster="gblinear"`
is also excluded. Explanations are skipped with more than 500 preprocessed input
columns, fewer than 20 training rows, or more than 100 classes. At most 1,000
validation rows are sampled for these plots.

The following plots are from the published **1.4.0** California Housing LightGBM
run. They use the learner's model-output scale, including its target scaling,
so the axes are not dollar amounts. The summary image was regenerated from the
saved model to correct overlapping bars; predictions and importance values are
unchanged.

### SHAP importance

Longer bars mean a larger average absolute contribution to model output across
the explained validation rows. This is a different calculation from permutation
importance, so the rankings can differ.

![LightGBM SHAP importance: median income has the largest average absolute contribution.](../assets/explainability/learner_fold_0_shap_summary.png)

### SHAP dependence plots

Each point represents a validation row. The horizontal axis shows a feature's
value; the vertical axis shows its SHAP contribution. Color shows the other
feature named beside the plot.

![SHAP dependence plots for the eight California Housing inputs.](../assets/explainability/learner_fold_0_shap_dependence.png)

### SHAP decision plots

The report illustrates up to ten best and ten worst predictions, ranked by their
prediction errors on the explained validation sample. Each line shows how feature
contributions move a prediction from the expected output to its final value.
Inspect both groups to see where the model behaves differently.

![SHAP decision paths for the ten smallest-error housing predictions.](../assets/explainability/learner_fold_0_shap_best_decisions.png)

![SHAP decision paths for the ten largest-error housing predictions.](../assets/explainability/learner_fold_0_shap_worst_decisions.png)

[Image provenance and checksums](../assets/explainability/evidence.json) identify
the saved runs used on this page. No models were retrained to refresh these plots.
