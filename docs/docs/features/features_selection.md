---
title: "Automatic Feature Selection"
description: "Understand the random-feature baseline, the nested LightGBM selector, and the limits of shared feature selection."
---
# Feature selection

Feature selection is **off by default in every mode**. Set
`features_selection=True` to try models with fewer input columns. AutoML first
chooses columns, then trains new candidates using those columns. Existing models
remain available for comparison and ensembling.

The procedure depends on the validation strategy.

## Ordinary CV or a single split

1. Select the best eligible current model and copy its hyperparameters and
   preprocessing.
2. Add a `random_feature`, sampled uniformly between -1 and 1, and train an
   additional model.
3. Compute permutation importance on each learner's validation rows. For each
   learner, the cutoff is `max(0, random_feature importance) + 0.000001`.
4. Drop an original input column if its importance is at or below the cutoff
   in at least half the learners where that column has an importance value.
5. Save the list in `drop_features.json`. Train a selected-feature version of
   the best eligible model from each supported family, subject to the budget.
   Skip this stage if no original columns would be dropped.

Supported families include XGBoost, LightGBM, CatBoost, Random Forest,
Extra Trees, Neural Network, RealMLP, TabM, Kumo and TabICLv2, when available.
The shared drop list applies to original input columns, not Goldmine's generated
columns or fold-specific feature identities.

## Automatic nested Compete validation

Below 20,000 training rows, automatic Compete uses nested validation. Its
feature selector works differently:

1. Choose the completed eligible candidate with the **best mean inner score**.
   Use that candidate's input feature set. Golden Features are included only
   when the winning candidate uses them.
2. Fit a separate LightGBM selector with an added random column on the first
   sampled inner training split of the first outer fold. Its preprocessing
   is fitted on those training rows.
3. Compute permutation importance on that inner validation split, with five
   repeats. The selector uses log loss for classification and MSE for regression.
4. Retain columns whose mean importance exceeds
   `max(0, random_feature importance) + 0.000001`. If none qualify, skip selection.
5. Save the decision in `shared_nested_features/selection.json` and try new
   candidates from eligible model families using the shared selected feature set.

This selects columns using one auxiliary LightGBM model, regardless of which
family supplied the best inner-scoring candidate. It does not choose columns
using the outer score or the final test score.

!!! warning "A shared selection is not independent across folds"
    Both procedures use labels to select columns and reuse that selection across
    folds. Rows used for selection can be validation rows in another fold, so
    the resulting CV scores are not an independent evaluation of the selection
    procedure. The nested audit flags this as validation leakage. Keep feature
    selection disabled for independent outer validation, and use an untouched
    test set to evaluate feature-selection experiments.

See [Golden Features](golden_features.md) for how formulas are selected and
[Modes](modes.md#automatic-validation-in-compete) for the default validation policy.
