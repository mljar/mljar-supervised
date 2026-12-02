---
title: "AutoML Modes and Training Budgets"
description: "Choose an MLJAR AutoML mode and understand how model search, training budgets, and algorithm early stopping affect your run."
---
# AutoML Modes

AutoML modes configure the model search for different training goals. Choose a
mode and time budget, then use the [training steps guide](automl.md) to understand
the work performed and the [model reports](reports.md) to compare results.

Golden features and feature selection are disabled by default in every mode. KMeans features,
feature discovery, and boost-on-errors are disabled by default. You can enable
them explicitly with `kmeans_features=True`, `feature_discovery=True`, or
`boost_on_errors=True`, subject to their validation requirements.

kNN is disabled in automatic Compete runs. You can still select it explicitly
by including `"Nearest Neighbors"` in the `algorithms` list.

Ensembles use up to 30 greedy rounds over the eligible candidate pool. In 1.4.0,
selection optimizes the arithmetic mean of the metric computed separately on
each validation fold, for every metric. Each fold/repeat has equal weight.
Nested CV uses outer predictions only; candidate tuning continues
to use inner mean scores. New members must reduce error by at least 1% relative
to both the best saved combination and the best existing-member weight update.
For AUC/R² this means relative reduction in `1 - score`; for RMSE/log loss it is
relative reduction in that loss. Existing members can be selected again to adjust
weights without this threshold. There is no fixed model-count cap. Numerical ties
prefer existing members, then candidate order. Selection history and the scoring
policy are saved in `Ensemble/ensemble.json`; saved ensembles retain their policy.
Individual candidates and the final ensemble are compared on the same mean
outer-fold score (ordinary fold mean without nested CV).

## Automatic validation in Compete

With `mode="Compete"` and `validation_strategy="auto"`, validation depends on
training row count after removing missing targets, unless fairness is enabled:

| Training rows | Validation |
|---|---|
| Fewer than 20,000 | 8 outer folds; evaluate 1 sampled split from 8 inner folds per outer fold |
| 20,000 or more | Ordinary 8-fold CV |

Both use one repeat, shuffled splits and split seed 1906. Classification is
stratified. These fold counts are not reduced by the timing probe or replaced
with holdout validation; the training budget limits how many candidates finish.
Explicit validation settings and previously saved runs retain their own policy.
When `sensitive_features` are supplied to `fit()` with automatic validation,
all modes use ordinary 8-fold CV with one repeat, shuffled splits, seed 1906,
and stratification for classification. This fairness policy applies at every
row count and bypasses nested CV. Fold counts are capped by available rows or
minority-class counts (five minority rows give five ordinary folds), without
duplicating rare-class rows before splitting. Explicit
non-nested validation settings remain supported; explicit nested fairness is
rejected. Existing saved results are not rewritten. Fairness tuning adapts to
validation results, so use an independent test set for final group metrics.
Other modes without fairness keep their existing defaults.

For nested CV, candidate tuning uses the mean of the sampled inner scores (normally 8).
The HTML leaderboard shows mean outer-fold scores.
The sampled split is deterministic (sampling seed 1906) and shared across
candidates within each outer fold.
Each outer partition chooses its neural epoch or boosting-round count using
only its sampled inner validation, then refits on the entire outer training partition. Outer
labels are used only to score predictions. Ensemble weights and the final
standalone-versus-ensemble choice use mean outer-fold scores. For ordinary
CV, the ensemble uses mean validation-fold scores. Prediction averaging for
inference is unchanged. Saved ensembles retain their original scoring policy.

Fold counts shrink only when data or class counts require it. For example,
five minority samples allow five outer folds, but each outer training partition
then contains only four minority samples: this requires four possible inner folds, with one sampled for evaluation. Fewer than two feasible inner folds raises an error.

Kumo and TabICLv2 retain full-training-data context for new-data prediction.
Nested classic and neural candidates average their outer-refitted models.
`nested-validation.json` records inner scores, split row identities, selected
refit parameters and outer scores. Historical sampled-inner policies, including
the frozen RC20 benchmarks, keep their original sampled splits.

??? details "Earlier release candidates: saved-run policies"

    ### Historical policies for saved runs

    The 1.4.0 rules above supersede these earlier defaults for new runs. Saved runs
    retain their recorded policy.

    RC20 uses Kumo Large/16 and TabICLv2/8 in the default stage, then Kumo
    Medium/8 and Small/8 in the first and second tuning rounds. Smaller checkpoints
    are independent candidates even when Large succeeds. Automatic estimator-count
    tuning is disabled. The frozen RC20 benchmark retains nested candidate scoring,
    full-data TFM inference, and pooled outer scoring with 1% new-member admission.
    Multiple Kumo sizes may enter the same ensemble, without a family cap.

    RC19 defaults `golden_features` and `features_selection` to disabled in every
    mode. The RC19 benchmark explicitly disables both stages, while retaining pooled
    outer ensemble scoring and the 1% new-member improvement threshold. Explicit
    opt-in and loading previously saved feature transformations remain supported.

    RC18 introduced the existing `golden_features` and `features_selection` controls
    inside automatic nested CV. After initial tuning and categorical encoding,
    Golden Features are discovered on the first sampled inner split of the first
    outer fold. Their formulas are frozen and shared across all folds. Feature
    selection follows, using a LightGBM selector fitted on that inner training
    partition and five-repeat permutation importance on its validation partition.
    Columns must exceed the random-feature importance (floored at zero plus 1e-6).
    Selection takes the feature set of the completed candidate with the best inner
    score. Generated columns are included only when that candidate uses them;
    otherwise selection considers only original columns. The source candidate and
    its feature definition are recorded in the selection cache. Original, `_GoldenFeatures`, and
    `_SelectedFeatures` candidates remain available for further tuning and ensembling.

    This is a shared-feature experiment: labels used to select the shared features
    can later appear in other outer holdouts. Reports and candidate audits explicitly
    mark this cross-fold validation leakage. Saved RC15–RC17 policies keep their
    previous behavior. Frozen artifacts under `shared_nested_features/` bind formulas
    and retained columns to the discovery data/split/settings using checksums.
    Preparation consumes the same total training budget as candidate fitting.

    Predictions accept raw original columns. Each model generates its frozen formulas
    before applying its retained-column mask; a dropped input can still be a formula
    dependency. Missing-value statistics and scaling remain fitted within each model's
    training partition, and are serialized for prediction/reload.

    RC15 introduced nested CV with stacking, feature discovery, KMeans features,
    boost-on-errors, and pre-split rare-class oversampling disabled. It removed the
    ensemble family limit and initially used 30 greedy rounds without an admission
    threshold. Later releases changed the threshold and row boundary as described
    above. Completed models can be reloaded; interrupted partial candidates are
    retained and excluded rather than silently retrained.

    ### Automatic validation for small datasets (RC14)

    Starting with `1.4.0rc14`, Perform, Compete and Optuna use **up to eight folds and one
    repeat** when training data has fewer than 5,000 rows or a classification task
    has fewer than 250 samples in its smallest class. Classification folds are
    shuffled and stratified, with split seed 1906. The smallest class count caps the
    fold count: five examples means at most five folds. Larger-data mode defaults
    are unchanged. Short Compete budgets may reduce the folds or choose a holdout split.
    Explicit `validation_strategy` settings and saved runs retain their settings.

    RealMLP and TabM use one neural seed per configuration, with shared checkpoint
    selection across its folds. Model training uses the base seed plus the repeat
    index, including when repeats are explicitly requested. Validation scores are
    averaged over folds; TabM keeps fixed `k=32`. Small-data stacking stays disabled.
    The default Kumo candidate remains Large with 16 estimators.

    RC14 Compete runs shortlist candidates within each algorithm family before greedy
    selection, using the training row count after removing missing targets and before
    oversampling. CV folds, repeats, and neural seeds do not multiply this count.

    | Training rows | Maximum candidates per family |
    | --- | ---: |
    | Below 1,000 | 1 |
    | 1,000–4,999 | 2 |
    | 5,000–9,999 | 3 |
    | 10,000–14,999 | 4 |
    | 15,000–20,000 (inclusive) | 5 |
    | Above 20,000 | No limit |

    Each complete model configuration counts as one candidate. Feature-engineered
    variants share their algorithm's family. Within each family, the candidates with
    the lowest saved validation loss are retained (mean fold loss for CV); equal
    losses preserve candidate order. Existing fairness and prediction-time eligibility
    checks apply before the family limit. This shortlist does not reduce model training.
    Other modes keep their unrestricted candidate pools.

    The resolved policy is saved in `params.json` and `progress.json` for consistent
    resumption. `Ensemble/ensemble.json` records the row count, limit, and included and
    excluded candidates per family. Older runs without policy metadata retain their
    original pool; saved ensemble weights are unchanged. The earlier frozen RC14
    benchmark wheel also retains its original unrestricted pool.

    The selector still uses 30 rounds, allows repeated selection to adjust weights,
    and has no minimum improvement threshold for admitting a new member. The previous
    0.5% admission threshold remains disabled for new RC14 ensembles.


## Algorithm early stopping in Compete

Starting with 1.4.0rc6, new ordinary Compete runs automatically stop further
original-feature tuning of algorithms that remain uncompetitive after at least
three successful, distinct configurations. There is no additional argument.
The existing search settings and time budget still determine how many initial
configurations can run. Changing only a random seed does not count as a new
configuration; failed and resource-skipped trials do not count.

The first successful, finite-scoring individual model after validation adjustment
provides a fixed reference. With every metric expressed in AutoML's lower-is-better
convention, further trials are skipped when:

```text
algorithm_best_loss - leader_loss > 0.20 * (reference_loss - leader_loss)
```

An algorithm must retain at least 80% of the leader's improvement over the
reference. This is **not** the same as requiring its raw error to be within 20%
of the leader. For example, reference log loss 1.0 and leader log loss 0.4 permit
an algorithm's best log loss up to 0.52. The same rule handles all built-in and
custom metrics, including negative scores, and is unchanged by a positive scale
factor or a score offset. Invalid comparisons and a leader that has not improved
over the reference do not trigger early stopping.

The check runs during random search and original-feature hill climbing, including
immediately before each fit. It compares completed models with the same validation
setup and sample weights. Changed-feature trials, their hill climbing, stacking,
and ensemble selection keep their existing opportunities. Previously trained
models and predictions remain available. Other modes, Optuna searches, and
fairness-driven searches retain their existing policies.

The stage ratios stay the same. Eligible algorithms share the tuning allowance,
subject to remaining wall-clock limits; unused time can carry into later stages.
This can improve how a fixed budget is spent without shortening the whole run.

AutoML prints one concise message per paused algorithm. The Markdown report links
to `algorithm_early_stopping.json`, containing reference/leader scores and skipped
candidates. Policy state is also saved in `progress.json`, so resumed runs retain
their decisions. Older interrupted runs without policy metadata keep their
original search behavior. Loading a completed model for prediction requires no
new calculations.

## Candidate time budgets in Compete

With a total time limit, ordinary Compete searches share each stage's allowance
among the participating algorithms. Default trials receive a whole-model budget,
including all validation folds and repeats, instead of a minimum of 60 seconds
per fold. Time spent on failed and timed-out attempts also consumes the algorithm's
stage allowance. This spending safeguard is separate from accuracy early stopping:
it does not label an algorithm uncompetitive before three successful configurations.

Before each fold, AutoML checks whether the remaining folds can fit the candidate
allowance. Backend fitting receives at most 80% of its current per-fold allowance,
leaving room for preparation and prediction. Deadlines are cooperative: individual
noninterruptible operations may overrun them. A timed-out configuration is retried
only when its allowance exceeds the previously observed timeout duration; changed
configurations and feature representations have separate histories.

Expected deadline stops are saved as skipped candidates in `budget_skips.json`,
linked from the model report, and summarized in the console. Genuine failures
remain in `errors.md`. Timing history is restored on resume. An explicit
`model_time_limit` retains control over per-model fitting, and searches without a
total time limit do not receive the new stage spending caps.

Stacking admission also reuses completed-fold timing from candidates that could
not finish. Compatible subsequent candidates are skipped before training when
the measured full-model estimate exceeds their allowance. For RealMLP, equal or
larger depth and width can reuse an estimate when input representation, validation,
device, batch settings and other cost settings match. Smaller networks or mixed
depth/width changes receive a new probe; no linear speedup is assumed. Other
algorithms initially require equivalent cost settings. A sufficiently larger
allowance permits another attempt. Successful measurements can revise estimates.

Observations persist in `progress.json`; budget-skip evidence identifies the source
attempt, estimated completion time and allowance. Admission skips do not create
observations or count toward accuracy early stopping. Existing model names and
stacking limits are unchanged.

## Feature-engineering stage ratios

Golden features, feature discovery, and KMeans are separate, sequential stages
when enabled. From RC19, all three are disabled by default.
Their combined scheduling budget is distributed as 30% golden features, 50%
feature discovery, and 20% KMeans. Each allocation covers feature preparation and
training the models that use those features; it is not a guaranteed runtime.

With all stages enabled, including mixed categorical encoding, the weights are:

| Stage | Weight | Approximate allocation in a one-hour Compete run |
| --- | ---: | ---: |
| Golden features | 0.0375 | 100 seconds |
| Feature discovery | 0.0625 | 167 seconds |
| KMeans features | 0.0250 | 67 seconds |

Their combined weight remains 0.125. Other stages keep their existing allocations.
If a feature stage is disabled or ineligible, its previous allocation is omitted
from the combined budget, and the 30:50:20 proportions are normalized among the
remaining feature stages. For example, golden features and feature discovery
without KMeans share their available budget in a 3:5 ratio. Unused time can carry
forward to later stages.

No API arguments or model-name postfixes change. These scheduling weights apply
when using `total_time_limit`; an explicit `model_time_limit` retains its existing
behavior. Previously built release wheels and their benchmark runs are unchanged.

## Built-in modes

There are 3 built-in modes available in `AutoML`:

- **Explain** - to be used when the user wants to explain and understand the data. 
- **Perform** - to be used when the user wants to train a model that will be used in real-life use cases.
- **Compete** - To be used for machine learning competitions (maximum performance!).

Kumo and TabICLv2 require [the optional TFM dependencies](../install.md#kumo-and-tabiclv2-on-cpu-or-nvidia-gpu).
Compete selects them automatically when the tested backend and CUDA are available.
For CPU runs, select `algorithms=["Kumo", "TabICLv2"]` explicitly in Compete mode.
They are not available in Explain, Perform, or Optuna mode.

| | |**AutoML Modes**| |
|--- |--- |--- |--- |
||**Explain**|**Perform**|**Compete**|
|| | ***Algorithms***| |
|Baseline|:fontawesome-solid-check:{: .green } |||
|Linear|:fontawesome-solid-check:{: .green } |:fontawesome-solid-check:{: .green } ||
|Decision Tree|:fontawesome-solid-check:{: .green } ||:fontawesome-solid-check:{: .green } |
|Random Forest|:fontawesome-solid-check:{: .green } |:fontawesome-solid-check:{: .green } |:fontawesome-solid-check:{: .green } |
|Extra Trees|||:fontawesome-solid-check:{: .green } |
|XGBoost|:fontawesome-solid-check:{: .green } |:fontawesome-solid-check:{: .green } |:fontawesome-solid-check:{: .green } |
|LightGBM||:fontawesome-solid-check:{: .green } |:fontawesome-solid-check:{: .green }|
|CatBoost||:fontawesome-solid-check:{: .green } |:fontawesome-solid-check:{: .green } |
|Neural Network|:fontawesome-solid-check:{: .green } |:fontawesome-solid-check:{: .green } |:fontawesome-solid-check:{: .green } |
|Nearest Neighbors|||Explicit selection only|
|[Kumo](sdm.md) (optional)|||:fontawesome-solid-check:{: .green } |
|[TabICLv2](sdm.md) (optional)|||:fontawesome-solid-check:{: .green } |
|Ensemble|:fontawesome-solid-check:{: .green } |:fontawesome-solid-check:{: .green } |:fontawesome-solid-check:{: .green } |
|Stacking|||:fontawesome-solid-check:{: .green } |
|||***Steps***||
|simple_algorithms|:fontawesome-solid-check:{: .green } |:fontawesome-solid-check:{: .green } |:fontawesome-solid-check:{: .green } |
|default_algorithms|:fontawesome-solid-check:{: .green } |:fontawesome-solid-check:{: .green } |:fontawesome-solid-check:{: .green } |
|not_so_random||:fontawesome-solid-check:{: .green } |:fontawesome-solid-check:{: .green } |
|golden_features||||
|insert_random_feature||||
|feature_selection||||
|hill_climbing_1||:fontawesome-solid-check:{: .green } |:fontawesome-solid-check:{: .green } |
|hill_climbing_2||:fontawesome-solid-check:{: .green } |:fontawesome-solid-check:{: .green } |
|ensemble|:fontawesome-solid-check:{: .green } |:fontawesome-solid-check:{: .green } |:fontawesome-solid-check:{: .green } |
|stack|||:fontawesome-solid-check:{: .green } |
|ensemble_stacked|||:fontawesome-solid-check:{: .green } |
|| | ***Validation***||
||75%/25% training/validation split|Ordinary CV: 5 folds by default; up to 8 for small data/classes|Nested below 20,000 rows; otherwise 8-fold CV|
|||***Explanations***||
||`explain_level=2`|`explain_level=1`|`explain_level=0`|
|Learning   curves|:fontawesome-solid-check:{: .green } |:fontawesome-solid-check:{: .green } |:fontawesome-solid-check:{: .green } |
|Importance   plots|:fontawesome-solid-check:{: .green } |:fontawesome-solid-check:{: .green } ||
|SHAP   plots|:fontawesome-solid-check:{: .green } |||
| | |***Tuning***||
|Parameters |`start_random_models=1`, `hill_climbing_steps=0`, `top_models_to_improve=0` |`start_random_models=5`, `hill_climbing_steps=2`, `top_models_to_improve=2`|`start_random_models=10`, `hill_climbing_steps=2`, `top_models_to_improve=3`|
|Models with default hyperparemeters | `1`|`1`|`1`|
|Models with **not_so_random** hyperparemeters | `0` |`4`|`9`|
|`hill_climbing` steps | `0`|`2`|`2`|
|Top models imporoved in each `hill_climbing` step | `0`|`2`|`3`|
|**Total models** tuned for each algorithm[^1] | `1`|about `13`[^2]|about `22`[^2]|

!!! note
    Automatic Compete validation keeps its fold counts when the time budget is short; fewer candidates may finish. Fairness uses ordinary CV in every mode. See [automatic validation](#automatic-validation-in-compete).


## Custom modes

User can define custom modes by setting the parameters in the `AutoML` constructor ([`AutoML` API](../api.md)).

Example setting:

```python
automl = AutoML(
    algorithms=["CatBoost", "Xgboost", "LightGBM"],
    model_time_limit=30*60,
    start_random_models=10,
    hill_climbing_steps=3,
    top_models_to_improve=3,
    golden_features=True,
    features_selection=False,
    stack_models=True,
    train_ensemble=True,
    explain_level=0,
    validation_strategy={
        "validation_type": "kfold",
        "k_folds": 4,
        "shuffle": False,
        "stratify": True,
    }
)
```

- It will train models with `CatBoost`, `Xgboost` and `LightGBM` algorithms.
- Each model will be trained for 30 minutes (`30*60` seconds). `total_time_limit` is not set.
- There will be trained about `10+3*3*2=28` unstacked models and `10` stacked models for each algorithm. (There is stacked up to `10` models for each algorithm)
- There will trained `Ensemble` based on unstacked models and `Ensemble_Stacked` from unstacked and stacked models.
- In total there will be about `3*28+2=86` models trained.
- `explain_level=0` means that there will be only learning curves saved. No other explanations will be computed.


[^1]: Not every algorithm is tuned. Models which are not tuned: `Baseline`, `Decision Tree`, `Linear`, `Nearest Neighbors`.
[^2]: 
    The exact number cannot be given, because sometimes the newly generated hyperparameters are rejected 
    during `not_so_random` or `hill_climbing` steps because of model duplicates or invalid hyperparameters set.
