---
title: "AutoML Training Steps and Model Search"
description: "Understand MLJAR AutoML training stages, from validation and initial models to feature engineering, hyperparameter tuning, and ensembles."
---
# Steps of AutoML

AutoML searches for models in stages. The stages available in a run depend on its
mode, algorithms, validation strategy, data, and remaining time. The terminal log
shows the scheduled stages; a scheduled stage can still be skipped when no
eligible candidate fits its constraints.

!!! note "Names of steps (`fit_level`)"
    The documentation uses exactly the same names as used in the code to describe each training level.
    You can see these names in the terminal during `AutoML` training.


## `adjust_validation`

New 1.4.0 automatic Compete runs choose validation from the training row count:
8 outer folds with 1 of 8 inner splits below 20,000 rows, and ordinary 8-fold CV
at 20,000 rows or more. Fold counts shrink only when row or class counts require
it. A short training budget limits completed candidates; it does not switch
these runs to holdout validation. Fairness uses ordinary CV.

You may see `adjust_validation` in older saved runs. That step used a fast
Decision Tree to estimate training cost and choose between holdout and CV.
Those runs keep their recorded validation settings.

Use [explicit validation splits](custom-validation.md) for grouped or time-ordered
data. See [automatic validation](modes.md#automatic-validation-in-compete) for
current defaults.

## `simple_algorithms`

After any validation adjustment, AutoML checks eligible simple algorithms:

- `Baseline`,
- `Decision Tree`,
- `Linear`.

The stage proposes one configuration for each selected simple algorithm. Cross-validation can train multiple folds for a configuration:

- `Baseline` will provide the baseline result without complex ML involved.
    - For classification, `Baseline` returns training class proportions as probabilities and the most frequent class as its predicted label.
    - `Baseline` returns the mean of the target from training data for regression tasks.
    - Compare models with this reference on the same evaluation data. Check whether any improvement persists on held-out data and matters for your application; there is no universal percentage threshold. See the [random-data example](../tutorials/random.md).
- `Decision Tree` fits a small tree. When explanations are enabled, its report can include a tree visualization to help inspect the learned rules.
- `Linear` will provide simple ML model. You can inspect coefficients of the model.

The models in this step should be quickly trained, so you will get fast intuition about your data and the solved problem.

## `default_algorithms`

This stage starts from each eligible algorithm's default configuration for the selected task. It provides initial models to compare and improve during later stages.

The following algorithms can be fitted in this step:

- `Random Forest`,
- `Extra Trees`,
- `Xgboost`,
- `LightGBM`,
- `CatBoost`,
- `Neural Network`,
- `Nearest Neighbors`.

Eligible optional Compete algorithms (`RealMLP`, `TabM`, `Kumo`, and `TabICLv2`)
can also run here when their dependencies and runtime requirements are satisfied.
The stage proposes one default configuration per eligible algorithm. A candidate
can be skipped or fail, and cross-validation can train several folds for that
configuration.

## `not_so_random`

This step performs Random Search over defined set of hyperparameters (hence the name).

The following algorithms can be fitted in this step:

- `Random Forest`,
- `Extra Trees`,
- `Xgboost`,
- `LightGBM`,
- `CatBoost`,
- `Neural Network`,
- `Nearest Neighbors`.

RealMLP and TabM can also participate. Kumo and TabICLv2 instead use the [ordered foundation-model search](sdm.md); the random-search candidate count below does not describe their search. For each random-search algorithm, up to `start_random_models-1` models are tuned (there is `-1` because one model is used in the `default_algorithms` step). The exact number cannot be given in advance, because in this step there can be models drawn with the same hyperparameters set, in such case the duplicate models are omitted.

For example, if you set:

```py
automl = AutoML(algorithms=["Xgboost", "CatBoost"], start_random_models=3)
```

If both algorithms remain eligible and the budget permits, the example proposes:

- `1` model for `Xgboost` and `1` model for `CatBoost` with default hyperparameters (`default_algorithms` step)
- `2` models for `Xgboost` and `2` models for `CatBoost` with randomly selected hyperparameters (`not_so_random` step)


!!! tip "Hyperparameters set for algorithm"
    You can check which hyperparameters will be optimized for each algorithm in `mljar-supervised` code.

    - To get list of all algorithms: check [`supervised/algorithms`](https://github.com/mljar/mljar-supervised/tree/master/supervised/algorithms) directory
    - To check hyperparameters for `Xgboost`: check [`supervised/algorithms/xgboost.py`](https://github.com/mljar/mljar-supervised/tree/master/supervised/algorithms/xgboost.py#L170). The hyperparameters are defined at the end of the file.



!!! info "To skip `not_so_random` step"
    Please set `start_random_models=1` in the `AutoML` constructor to skip `not_so_random` step.


## `mix_encoding`

When eligible categorical columns and algorithms are available, this stage tries
alternative categorical encodings and compares the resulting models on the same
validation strategy. It does not replace the encodings of already trained models.
Set `mix_encoding=False` to disable it.

## `golden_features`

Golden features combine numerical input columns with arithmetic operations and
rank the resulting candidates. AutoML tries these features with up to three
eligible non-TFM families, reusing their best candidates' hyperparameters. Generated
features are candidates for validation, not a guarantee of better predictions.
Candidate names use the `_GoldenFeatures` suffix. Compete saves shared formulas
under `golden_features_recurrence/`. Other modes with ordinary validation save
formulas separately for each learner under `golden_seeded/`.

See [Golden Features](golden_features.md) for transformation details.
This stage is enabled by default in Compete from 1.4.1. It searches five splits
of all training data and retains only 5/5 matches. Kumo and TabICLv2 are excluded.
Set `golden_features=False` to opt out. Shared label-informed formulas affect
validation independence; see the linked page for details.

## `feature_discovery`

This stage uses the included `features-goldmine` package to propose up to three
feature sets. It follows `golden_features` and precedes `kmeans_features`.
This step is disabled by default, including in Compete mode. Set
`feature_discovery=True` with ordinary shuffled validation to enable it; no
optional installation extra is needed. Nested validation disables this stage
even when explicitly requested.

AutoML selects up to three eligible parent models, subject to
`top_models_to_improve` and the remaining budget. It reuses each parent's
hyperparameters and preprocessing, which may already include golden features.
The generator is fitted separately inside each training fold. Training uses
out-of-fold target encodings; validation and prediction use frozen mappings.
Shuffled split and K-fold validation are supported; custom, grouped, and
time-ordered validation are not supported by this stage.

Candidates use the `_FeatureDiscovery_<SetName>` suffix. Only sets available
across the required folds are tried. Model reports link to Markdown and JSON
transformation descriptions under `feature_discovery/` in the results directory.
Reloading a model reuses the saved transformations; it does not repeat discovery.

The scheduler reserves time for training the resulting candidates. When all
three feature-engineering stages are enabled, their combined scheduling
allocation is shared **30% golden features, 50% feature discovery, and 20% KMeans**.
These are proportions of the feature-engineering allocation, not of the entire
run or guaranteed wall-clock durations. See [Modes](modes.md) for scheduling
weights and [Feature discovery](feature_discovery.md) for eligibility, profiles,
resource limits, and saved artifacts.

## `kmeans_features`

This stage adds distances to cluster centers and a cluster assignment derived
from numerical columns. Imputation, scaling, and clustering are fitted on each
training fold and saved for validation and prediction. AutoML tries up to three
eligible parent configurations; model names use `_KMeansFeatures`.
This stage is disabled by default. Set `kmeans_features=True` with compatible
ordinary validation to enable it. Nested validation disables this stage.

## `insert_random_feature`

This is the preparation stage for [feature selection](features_selection.md),
which is off by default. With ordinary validation, AutoML retrains the best
eligible model with a random column, computes permutation importance, and saves
original columns that fail the random-feature comparison in `drop_features.json`.

With nested validation, the best inner-scoring candidate supplies the input
feature set, including Golden Features only if that candidate uses them. A
separate LightGBM selector runs on the first sampled inner split of the first
outer fold and saves `shared_nested_features/selection.json`.

## `features_selection`

This stage trains new candidates with the selected columns, reusing eligible
models' hyperparameters. The selection is shared across folds. Because labels
help choose columns, this sharing introduces validation leakage; nested
validation does not make the shared selection independent. See
[feature selection](features_selection.md) for the exact rules and supported
families.

Set `features_selection=True` to try both stages. Leaving it disabled skips
both preparation and training on selected features.


## `hill_climbing`

In the `hill_climbing` step the fine tuning of models is done :muscle:.

There can be several `hill_climbing` steps, they are described with counter at the end of step name. For example, `hill_climbing_1`, `hill_climbing_2`, ... The number of `hill_climbing` steps is controlled with `hill_climbing_steps` parameter in `AutoML` constructor.

In each `hill_climbing` step, the top performing models from each eligible algorithm are tuned further. Kumo and TabICLv2 do not participate in this random parameter tuning. The number of selected top models is controlled with `top_models_to_improve` parameter from `AutoML.__init__()`.

If a model is selected for further tuning, then only one randomly selected hyperparameter from its setting is changed. The selected hyperparameter will be changed in two directions.

!!! example "How are hyperparameters fine tuned?"
    Example:

    - We have top model `Xgboost`, with `max_depth=5`.
    - The `max_depth` is selected for further tuning. The `max_depth` can take values from array `[1, 2, 3, 4, 5, 6, 7, 8, 9]`.
    - There will be created two new `Xgboost` models with `max_depth=4` and `max_depth=6`.

!!! info "To skip `hill_climbing` steps"
    Please set `hill_climbing_steps=0` in the `AutoML` constructor to skip `hill_climbing` steps.

## `ensemble`

This stage selects a weighted combination of eligible models using their saved
validation or out-of-fold predictions. It runs up to **30 greedy selection
rounds**, retaining the best validation combination. A model may be selected
more than once to increase its weight, so the final ensemble can contain fewer
than 30 distinct members. It does not necessarily include every trained model.
The round limit is fixed and is not a public parameter.

!!! info "To skip `ensemble` step"
    Please set `train_ensemble=False` in the `AutoML` constructor to skip `ensemble` step.

## `stack`

Stacking trains additional models on the original input columns plus predictions
from selected earlier models. For training rows, these added columns come from
saved **out-of-fold predictions**: the corresponding base fold did not train on
those rows. AutoML reuses these evaluation predictions rather than predicting
the training rows with a model fitted on all of them.

AutoML selects at most **five valid base models per algorithm**, ranked by
validation loss. This is an input limit per algorithm, not a five-model limit
for the whole run. Baseline models, random-feature probes, ensembles, and existing
stacks are excluded; fairness constraints apply when enabled. Eligible selected
configurations are retrained on the expanded input, with names ending in
`_Stacked`. Training-cost checks can skip unaffordable candidates.

At inference, AutoML computes the required base predictions, builds the saved
stacked-column schema, and then predicts with the stacked model. Predictions
shared by ensemble or stacking dependencies are reused within that prediction
request. The cache is not retained between separate prediction calls.

Split and repeated validation disable stacking. Automatic validation adjustment
can also disable it for small datasets. The number of available models, remaining
time, class count, and fairness constraints can prevent stacking from starting.
Setting `stack_models=True` requests stacking but does not override these checks.
Keep the complete saved results directory so the base models remain available.
See [Stacking and ensembles](stacking-ensemble.md) for dependency selection.

!!! info "To skip `stack` step"
    Please set `stack_models=False` in the `AutoML` constructor to skip `stack` step.


## `ensemble_stacked`

This stage selects a weighted combination from eligible ordinary and stacked
models using the same limit of 30 selection rounds. A selected stacked member
also needs its upstream base models, so this limit does not bound the total
prediction dependency count. The stage is scheduled when both `stack_models`
and `train_ensemble` are enabled and remains subject to stacking constraints.

!!! info "To skip `ensemble_stacked` step"
    Please set `train_ensemble=False` in the `AutoML` constructor to skip `ensemble` step.
