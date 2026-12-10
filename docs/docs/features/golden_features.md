---
title: "Golden Features for Automated Feature Engineering"
description: "How MLJAR AutoML creates arithmetic features, selects them using labels, and reuses them across validation folds."
---
# Golden Features

Golden Features combine pairs of numeric columns using differences, ratios in
both directions, sums and products. In **1.4.1 they are enabled by default in
Compete**, and remain off by default in other modes. Set `golden_features=False`
to disable them. A positive integer controls the discovery shortlist size,
for example `golden_features=10`.

Compete runs a separate shuffled **five-fold search on all training data**, with
stratification for classification. Each fold ranks formulas using its own
training and validation rows. Only formulas shortlisted in **all five folds**
are kept. Missing-value medians are fitted on that discovery fold's training
rows. Fewer than five samples in a class, an exhausted discovery budget, or no
unanimous matches means no Golden Features are added.

AutoML tries the shared formulas with the best eligible candidate from up to
three non-TFM families, reusing their hyperparameters. **Kumo and TabICLv2 never
receive Golden Features.** RealMLP, TabM and traditional ML models are eligible.
Original models remain available for tuning and ensembling. Adding features
does not guarantee better predictions. Discovery and training share the existing
time budget.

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
In Compete this is the shortlist size **per discovery fold**, not a promised
number of final features. The 5/5 intersection can be smaller or empty. An
explicit positive integer overrides the shortlist size. At most 250,000
input-column pairs are sampled with the run's random seed.

## Which rows are used?

| Validation | Discovery inputs and reuse |
| --- | --- |
| Compete, with automatic or explicit validation | Five-fold discovery uses all training rows. Shared 5/5 formulas are saved under `golden_features_recurrence/golden.json`; split indices, per-fold shortlists and discovery medians are in `discovery.json` alongside it. Each model fits its own transformation medians using only its training partition. |
| Other modes, explicitly enabled with ordinary CV or a single split | Each learner discovers formulas using only its training partition. It samples at most 10,000 rows, uses one quarter for the small trees and the remainder for scoring. Formulas are saved in `golden_seeded/<model>/<fold-and-seed>/golden_features.json`; different folds can choose different formulas. |

!!! warning "Shared formulas affect validation independence"
    In Compete's shared-feature procedure, rows whose labels helped select
    formulas can later be validation rows in another outer fold. The nested
    audit records this as validation leakage. Set `golden_features=False`
    when you need independent outer validation; evaluate experiments on a
    separate untouched test set. This also applies to ordinary CV in Compete;
    shuffled full-data discovery does not respect group or time boundaries.
    Other modes with ordinary CV fit discovery separately within each learner's
    training partition.

The separate [feature discovery](feature_discovery.md) stage uses Goldmine and
has its own fold-specific fitting policy. It supports ordinary shuffled
validation and is disabled in nested validation.
