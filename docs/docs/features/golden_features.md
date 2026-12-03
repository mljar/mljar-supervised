---
title: "Golden Features for Automated Feature Engineering"
description: "How MLJAR AutoML creates arithmetic features, selects them using labels, and reuses them across validation folds."
---
# Golden Features

Golden Features combine pairs of numeric columns using differences, ratios in
both directions, sums and products. They are **off by default in every mode**.
Set `golden_features=True` to try them, or use a positive integer to request a
feature count, for example `golden_features=10`.

AutoML tests the resulting features with up to three eligible current models,
reusing their hyperparameters. Original models remain available. Adding features
does not guarantee better predictions.

## How features are chosen

For each candidate formula, AutoML fits a depth-3 decision tree using that single
feature and scores it on separate discovery-validation rows. The score is log
loss for classification and mean squared error (MSE) for regression, regardless
of the main AutoML metric. For a fixed set of rows, MSE and RMSE rank these
candidates in the same order.

**Labels are used to choose the formulas.** This is supervised feature selection,
not just arithmetic preprocessing. Final held-out test data must stay outside
`fit()` and outside feature discovery.

The automatic count is **10% of the numeric inputs considered, rounded down,
with a minimum of 10 and a maximum of 100**, limited by available formulas.
An explicit positive integer overrides this count when it is smaller than the
number of available formulas. At most 250,000 input-column pairs are sampled.

## Which rows are used?

| Validation | Discovery inputs and reuse |
| --- | --- |
| Ordinary CV or a single split | Each learner discovers formulas using only its training partition. It samples at most 10,000 rows, uses one quarter for the small trees and the remainder for scoring. Formulas are saved in `golden_seeded/<model>/<fold-and-seed>/golden_features.json`; different folds can choose different formulas. |
| Automatic nested Compete | Discovery uses the first sampled inner training/validation split of the first outer fold, without the ordinary 10,000-row subsample. The formulas are saved under `shared_nested_features/golden.json` and reused across all folds and candidates. |

!!! warning "Shared formulas affect validation independence"
    In the nested shared-feature procedure, rows whose labels helped select
    formulas can later be validation rows in another outer fold. The nested
    audit records this as validation leakage. Leave Golden Features disabled
    when you need independent outer validation; evaluate experiments on a
    separate untouched test set. Ordinary CV instead fits discovery separately
    within each learner's training partition.

The separate [feature discovery](feature_discovery.md) stage uses Goldmine and
has its own fold-specific fitting policy. It supports ordinary shuffled
validation and is disabled in nested validation.
