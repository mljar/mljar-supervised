---
title: "Ensembles and Stacking"
description: "Learn how MLJAR AutoML combines models, chooses ensemble weights, and applies the 1% improvement rule."
---
# Combine models with an ensemble

An ensemble combines predictions from several trained models. A model that is
weaker on its own can still help if it makes different mistakes from the others.
The model with the highest individual score does not necessarily receive the
largest ensemble weight.

AutoML builds ensembles by default. Open the **Ensemble** row in the
[report](reports.md) to see its members and weights.

## How models are selected

1. Start with the best eligible model on validation data.
2. Try adding each eligible model and measure the combined predictions.
3. Keep the best allowed addition. A model already selected can be picked again
   to increase its weight.
4. Repeat for up to **30 rounds**, retaining the best combination found.

A model's weight is its selection count divided by the total selections in the
retained combination. Selecting a model again changes its weight; it does not
train another copy. There is no per-family candidate cap for new 1.4.0 runs.
Fairness and prediction-time constraints can limit which models are eligible.

## The 1% improvement rule

A **new member** must reduce validation error by at least **1%**. This rule applies
at **every dataset size**, including datasets with 20,000 or more training rows.
Changing the weights of existing members does not need to meet this threshold.

| Metric | What counts as a 1% improvement? |
| --- | --- |
| RMSE | 100 → 99 or lower |
| Log loss | 0.200 → 0.198 or lower |
| AUC | 0.900 → 0.901 or higher: error is `1 − AUC` |
| R² | 0.800 → 0.802 or higher: error is `1 − R²` |

The comparison is against the better of the best saved combination and the best
available weight adjustment using existing members in that round. Numerical ties
prefer existing members, then candidate order.

The threshold and round limit are internal settings, not public `AutoML`
arguments. Saved ensembles retain their original selection policy and weights.

## Which predictions are used?

Ensemble selection uses **validation predictions**, never test-set predictions.
For cross-validation, the metric is computed separately on each fold and then
averaged, giving each fold/repeat equal weight. It does not optimize one metric
computed after pooling all rows together. Holdout validation uses its single
validation score.

With nested CV, candidate tuning uses inner scores, while ensemble selection
uses predictions on the held-out **outer** folds. The leaderboard and the final
choice between a standalone model and an ensemble use mean outer-fold scores.

Automatic Compete validation uses 8 outer folds with 1 sampled inner split out
of 8 below 20,000 training rows, and ordinary 8-fold CV at 20,000 rows or more.
Small class counts can reduce the number of folds. See
[validation settings](modes.md#automatic-validation-in-compete) for fairness
and explicit-split behavior.

## Predictions on new rows

The selected models predict the new rows, and their predictions are combined
using the saved weights. Nested classic and neural models average their
outer-refitted learners. Under nested validation, Kumo and TabICLv2 use a saved
context with all training rows for new-data prediction; their validation scores
still come from held-out rows. Full-data TFM preprocessing is fitted separately. Oversized contexts are
skipped rather than truncated.

Keep the complete saved results directory: an ensemble needs its member models
and their preprocessing. See [save and load](save-and-load-models.md).

## How is stacking different?

**Ensembling** combines existing predictions. **Stacking** trains additional
models using other models' predictions as extra inputs, so it requires more
training and prediction work.

Stacking is disabled for automatic nested Compete validation. Where stacking is
eligible, new stacks use at most five inputs per algorithm, ranked by internal
validation loss. Baselines, random-feature probes, ensembles and existing stacked
models are excluded from those inputs. For classification, stacking is disabled
when any observed class contains less than 15% of the training rows, even with
`stack_models=True`.

Kumo and TabICLv2 predictions can be inputs to other stacked learners, but AutoML
does not train new TFM models on stacked data. RealMLP and TabM can be stacked
learners. A final ensemble can combine eligible ordinary and stacked models.

??? details "Saved weights, timing and older runs"

    Selection history, weights and the scoring policy are saved in
    `Ensemble/ensemble.json`. Existing runs retain their recorded policies;
    loading a report does not reconstruct the ensemble.

    When `max_single_prediction_time` is set, shared prediction dependencies
    are counted once. Timings are measured on the training machine.

    Reports distinguish ordinary and stacked models in performance plots.
    Older saved stacks can still be loaded with their original inputs.
