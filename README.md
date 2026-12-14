<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/docs/assets/readme/header-dark.svg" />
    <img src="docs/docs/assets/readme/header-light.svg" alt="MLJAR AutoML" width="260" />
  </picture>
</p>

<h1 align="center">Machine learning for your tabular data</h1>

<p align="center">
  A Python AutoML package to train models, discover features, and explain predictions.
</p>

<p align="center">
  <a href="#quickstart"><img src="docs/docs/assets/readme/button-quickstart-classic.svg" alt="Quickstart" width="144" height="42" /></a>
  <a href="https://supervised.mljar.com/examples/"><img src="docs/docs/assets/readme/button-tutorials-classic.svg" alt="Explore tutorials" width="144" height="42" /></a>
  <a href="https://mljar.com/studio/"><img src="docs/docs/assets/readme/button-studio-classic.svg" alt="Explore MLJAR Studio" width="172" height="42" /></a>
</p>

<p align="center">
  <a href="release.md"><img src="https://img.shields.io/badge/Release-1.4.1-0099cc" alt="Release: 1.4.1" /></a>
  <a href="https://supervised.mljar.com/install/"><img src="https://img.shields.io/badge/Python-3.11%E2%80%933.14-004666" alt="Supported Python versions: 3.11, 3.12, 3.13, and 3.14" /></a>
  <a href="https://github.com/mljar/mljar-supervised/actions/workflows/run-tests.yml"><img src="https://github.com/mljar/mljar-supervised/actions/workflows/run-tests.yml/badge.svg" alt="Tests: latest workflow status" /></a>
</p>

## One AutoML to rule them all

**New in 1.4.1:** Compete discovers Golden Features with a five-fold agreement
rule and tries them on non-TFM models. See the [release notes](release.md).

**New in 1.4:** RealMLP, TabM mini, Kumo, and TabICLv2 join the classic
algorithms in MLJAR AutoML. Compare three model families through the same Python
interface and see their validation results in one leaderboard.

| Model family | Examples | How to get started |
| --- | --- | --- |
| Classic machine learning | Linear models, Random Forest, XGBoost, LightGBM, CatBoost | Included in the base install |
| New neural architectures | RealMLP, TabM mini | Add the optional `[realmlp]` or `[tabm]` package extras |
| Tabular foundation models (TFMs) | Kumo, TabICLv2 | Add `[tfm]`; pretrained models download on first use |

This README describes **MLJAR AutoML 1.4.1**. See the
[installation guide](https://supervised.mljar.com/install/)
for CPU/GPU setup. Optional models run in **Compete** mode and depend on your
hardware and available memory.

[See the model comparison example](#compare-classic-neural-and-foundation-models) ·
[Read the release notes](release.md)

## Quickstart

In an activated Python virtual environment, install version 1.4.1:

```bash
python -m pip install "mljar-supervised==1.4.1"
```

Supports **Python 3.11, 3.12, 3.13, and 3.14**.
See [tested environments](tests/README.md#python-compatibility) for platform and optional-backend details.

Predict the species of an Iris flower from four measurements. This small dataset
comes with scikit-learn, so you can run the example without downloading data.
We keep 30 flowers out of training to check the predictions.

<!-- README_QUICKSTART_START -->
```python
from sklearn.datasets import load_iris
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from supervised import AutoML

# Predict the flower species from four measurements.
X, y = load_iris(return_X_y=True, as_frame=True)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

# AutoML runs in Explain mode by default.
automl = AutoML()
automl.fit(X_train, y_train)

predictions = automl.predict(X_test)
print(f"Test accuracy: {accuracy_score(y_test, predictions):.1%}")
automl.report()  # Creates AutoML_1/README.html.
# Save example inputs so the reload example also works in a new Python session.
X_test.head(3).to_csv("iris_new_rows.csv", index=False)
```
<!-- README_QUICKSTART_END -->

Run this in a new working folder, or use the complete [quickstart script](examples/scripts/quickstart.py).
The default Explain mode trains and compares models, then generates explanations.
Its default training budget is one hour; this small example can finish much sooner.

In our recorded 1.4.0 run, the selected model predicted **29 of 30 held-out
flowers correctly (96.7%)**. Training finished in about 21 seconds. This is one
small test split, not a general accuracy claim.
[Recorded output and setup](examples/readme/README.md).

<details>
<summary>See the full recorded output</summary>

```text
   ______________
  [______________]
  /              \      mljar automl
 |     mljar      |     Automated Machine Learning
 |     automl     |     v1.4.0
  \______________/

Mode: Explain
Training budget: 1 hour
CPU thread limit: all available (n_jobs=-1)
GPU availability: could not be checked
Results directory:
  AutoML_1

Task: multiclass classification
Model selection metric: log loss (lower is better)

Validation: stratified holdout (75% training / 25% validation)
Stacking: disabled (holdout validation)
Ensembling: enabled

Planned steps:
  1. Simple models
  2. Default models
  3. Ensemble

Algorithms to try:
  Simple models: Baseline, Decision Tree, Linear
  Default models: XGBoost, Neural Network, Random Forest

Models and steps may be skipped if time runs out.

[1/3] Simple models...
  Up to 3 models to check.
  1_Baseline                             log loss 1.098612   0.26s
  2_DecisionTree                         log loss 0.544928   3.26s
  3_Linear                               log loss 0.206915   2.27s

[2/3] Default models...
  Up to 3 models to check.
  4_Default_Xgboost                      log loss 0.292896   2.74s
  5_Default_NeuralNetwork                log loss 0.545326   2.27s
  6_Default_RandomForest                 log loss 0.132399   2.92s

[3/3] Ensemble...
  Up to 1 model to check.
  Ensemble                               log loss 0.120196   0.65s
Selected models:
  6_Default_RandomForest                 52.17%
  2_DecisionTree                         47.83%

Training finished in 20.84s
Models trained: 6 (excluding ensembles)
Selected model: Ensemble
Validation log loss: 0.120196
Ensemble weights:
  6_Default_RandomForest                 52.17%
  2_DecisionTree                         47.83%

Report:
  AutoML_1/README.md
Test accuracy: 96.7%
[0 2 1]
```

Training compares models using validation data. The final test accuracy above
uses the separate 30-row test set. The last line shows predictions after reloading
the saved model. Paths below the run folder are shortened in this display; the
[original log](docs/docs/assets/readme/quickstart-output.txt) is unchanged.
Times and results can vary between machines.

</details>

Open **`AutoML_1/README.html`** to explore the leaderboard and model reports.
In a folder with existing runs, AutoML chooses the next available `AutoML_N` name.
The target labels are `0` (setosa), `1` (versicolor), and `2` (virginica).

### Use the saved model

Training saves your models automatically. In a new Python session:

<!-- README_RELOAD_START -->
```python
import pandas as pd
from supervised import AutoML

saved_model = AutoML(results_path="AutoML_1")
new_rows = pd.read_csv("iris_new_rows.csv")
print(saved_model.predict(new_rows))
```
<!-- README_RELOAD_END -->

The quickstart saves three held-out example inputs to `iris_new_rows.csv`.
For your own rows, supply the same input columns. Keep the complete
`AutoML_1` directory; shared preprocessing files are needed too.
Use a new results path when starting another training run.

<a id="automated-machine-learning"></a>
<a id="whats-good-in-it"></a>

## Automatic documentation

**See which models were trained and how they performed.** Every successful run
creates a leaderboard and reports for individual models. Follow a model link to
inspect its settings, validation results, and available explanations.

[![Iris leaderboard in the MLJAR AutoML 1.4.0 report, showing six models and their ensemble.](docs/docs/assets/readme/iris-report/leaderboard@3x.png)](https://supervised.mljar.com/assets/readme/iris-report/report.html)

*The report from the default Iris quickstart above, trained with 1.4.0.
[Open the full report](https://supervised.mljar.com/assets/readme/iris-report/report.html).*

Model reports can include feature importance, learning curves, confusion matrices,
and SHAP explanations, depending on the model and `explain_level`.

[![Random Forest model report in MLJAR AutoML 1.4.0, with its validation score, settings, and validation details.](docs/docs/assets/readme/iris-report/model@3x.png)](https://supervised.mljar.com/assets/readme/iris-report/report.html)

*The Iris Random Forest report. Open the full report and choose
`6_Default_RandomForest` to explore its explanations.*

Need reports in your own workflow? Read them as Markdown, a dictionary, or JSON:

```python
report = automl.report_structured(format="dict")
```

[Explore automatic reports](https://supervised.mljar.com/features/reports/) ·
[Model explanations](https://supervised.mljar.com/features/explain/)

## Feature engineering

**Try additional features and check whether they help.** AutoML handles missing
values and categorical inputs, can construct numeric combinations with golden
features, and can use feature discovery to propose additional sets of columns.
Feature selection can also test models with fewer inputs.
In **Compete**, Golden Features are enabled by default: a separate five-fold
search on all training rows keeps only formulas shortlisted in **all five folds**.
AutoML tries them with up to three non-TFM families; Kumo and TabICLv2 keep the
original inputs. Set `golden_features=False` to disable this stage.
Feature selection and feature discovery (`features-goldmine`) remain off by
default. Automatic nested validation also disables feature discovery.
To experiment with Goldmine discovery, explicitly choose
ordinary shuffled cross-validation and keep a separate test set:

```python
# Use your training data in X_train and y_train.
feature_search = AutoML(
    results_path="AutoML_Features",
    mode="Compete",
    total_time_limit=3600,
    validation_strategy={
        "validation_type": "kfold", "k_folds": 8, "repeats": 1,
        "shuffle": True, "stratify": True, "random_seed": 1906,
    },
    golden_features=False,
    features_selection=False,
    feature_discovery=True,
)
feature_search.fit(X_train, y_train)
```

Feature discovery is included in the base installation. In a small synthetic
example, it generated `length_mul_width`, `material_te` (target encoding), and
`material_freq`, among other columns. The saved report records their definitions.

[![Validation RMSE on synthetic data: original columns 3.660, golden features 1.959, feature discovery 0.473. Lower is better.](docs/docs/assets/readme/feature-comparison.svg)](https://supervised.mljar.com/features/feature_discovery/)

*Measured with 1.4.0b1, the same Linear algorithm, and the same validation split.
The synthetic target includes a length × width interaction, so this illustrates
how generated features can help a linear model. It is not a general benchmark.
[Reproduce this example](examples/readme/README.md).*

Feature discovery fits transformations inside training folds and reuses them
for prediction. It currently supports shuffled split and ordinary K-fold
validation; nested, custom, grouped, and time-ordered validation need a different
workflow. Set `stratify=False` in the example for regression.

Shared Golden Features use training labels to choose formulas before reusing them
across validation folds. Their validation scores are therefore exploratory;
evaluate on a separate untouched test set. Set `golden_features=False` and keep
feature selection disabled when independent outer validation is required.

[Golden features](https://supervised.mljar.com/features/golden_features/) ·
[Feature discovery](https://supervised.mljar.com/features/feature_discovery/) ·
[Feature selection](https://supervised.mljar.com/features/features_selection/)

<a id="tabular-foundation-models"></a>

## Compare classic, neural, and foundation models

Use familiar algorithms or add neural and pretrained models. AutoML compares
their validation results.

![Classic models are included. Neural models RealMLP and TabM, and foundation models Kumo and TabICLv2, need an optional install.](docs/docs/assets/readme/model-families.svg)

Install the optional backend using the
[CPU or NVIDIA GPU setup instructions](https://supervised.mljar.com/install/),
then select the models you want to compare:

```python
foundation_search = AutoML(
    results_path="AutoML_FoundationModels",
    mode="Compete",
    algorithms=["LightGBM", "Kumo", "TabICLv2"],
    total_time_limit=3600,
)
foundation_search.fit(X_train, y_train)
```

Model weights download on first use. Hardware, memory, task, and sample-weight
support differ between backends. Standard CPU examples do not need these extras.

[Kumo and TabICLv2](https://supervised.mljar.com/features/sdm/) ·
[RealMLP](https://supervised.mljar.com/features/realmlp/) ·
[TabM](https://supervised.mljar.com/features/tabm/)

## Fairness aware training

**Measure group differences and evaluate bias mitigation.** Supply sensitive
features separately and choose the fairness metric that fits your question.
AutoML reports group metrics and can train reweighted candidates to try to meet
the selected threshold.

```python
# Binary classification; sensitive_train has one row per training example.
# Its columns identify the groups you want to evaluate.
fairness_search = AutoML(
    results_path="AutoML_Fairness",
    algorithms=["Linear", "LightGBM"],
    fairness_metric="demographic_parity_ratio",
    fairness_threshold=0.8,
)
fairness_search.fit(X_train, y_train, sensitive_features=sensitive_train)
```

[![On 200 synthetic test rows, accuracy changes from 0.775 to 0.740 and demographic parity ratio from 0.477 to 0.610 after mitigation. Both ratios remain below 0.8.](docs/docs/assets/readme/fairness-comparison.svg)](https://supervised.mljar.com/tutorials/fairness-binary-classification/)

*This synthetic example uses two artificial groups. The ratio compares their
positive prediction rates; closer to 1 means more similar rates. Mitigation
improved this ratio but lowered accuracy, and the test ratio remained below 0.8.
It does not establish fairness for a real application.
[Recorded setup and results](examples/readme/README.md).*

With `sensitive_features` and automatic validation, fairness runs use ordinary
8-fold CV with one repeat, shuffled splits, and seed 1906 in every mode.
Classification is stratified; fold counts decrease only when row or class counts
require it. Explicit non-nested validation settings remain supported; nested
fairness is rejected. Fairness tuning reuses validation results, so reserve an
independent test set for final performance and group metrics.

[Binary classification tutorial](https://supervised.mljar.com/tutorials/fairness-binary-classification/) ·
[Multiclass](https://supervised.mljar.com/tutorials/fairness-multiclass-classification/) ·
[Regression](https://supervised.mljar.com/tutorials/fairness-regression/)

## Generate web apps for trained models

**Let others make predictions through a web interface.** Export a trained model
as a Mercury app with inputs for one row or a CSV upload for batch predictions.

![Workflow: export a saved model, run a local app for single-row or batch predictions, then share or host it.](docs/docs/assets/readme/app-workflow.svg)

```python
# Continue from the trained quickstart model.
automl.app(title="Iris species prediction")
```

The base package generates the files. Install the optional runtime to run them:

```bash
python -m pip install 'mljar-supervised[apps]==1.4.1'
```

```python
automl.local_app()  # Starts the app locally and opens your browser.
```

When you are ready to publish, use `automl.publish_app()` or host the generated
files yourself. Publishing is a separate action; generating an app does not put
it online.

[Build a prediction app](https://supervised.mljar.com/features/apps/) ·
[Classification tutorial](https://supervised.mljar.com/tutorials/app-classification/) ·
[Regression tutorial](https://supervised.mljar.com/tutorials/app-regression/)

## Customize your workflow

**Choose how models are trained, compared, and evaluated.** Set the budget,
algorithms, validation strategy, and metric for your problem.

### Available modes

| Mode | Starting point for |
| --- | --- |
| `Explain` | Exploring data and inspecting model explanations |
| `Perform` | Training models with a balance of search and prediction cost |
| `Compete` | A broader model search with sampled nested validation on smaller data and greedy ensembles |
| `Optuna` | Hyperparameter search with a separate tuning budget per algorithm |

Modes provide defaults; you can override individual settings. The quickstart
uses `Explain`. See [modes](https://supervised.mljar.com/features/modes/) and
[training stages](https://supervised.mljar.com/features/automl/) for details.

### How Compete validates and predicts

With automatic validation, the policy depends on the number of training rows:

| Training rows | Validation |
| --- | --- |
| Fairness enabled (any size) | Ordinary 8-fold cross-validation |
| Fewer than 20,000, without fairness | 8 outer folds; evaluate **one seeded split out of 8 inner splits** within each outer training partition |
| 20,000 or more, without fairness | Ordinary 8-fold cross-validation |

This is sampled nested validation, not a full 64-fit inner search. Splits are
shuffled with seed 1906, and classification is stratified. Each candidate uses
the same sampled splits. Fold counts decrease only when row or class counts
require it; five minority-class rows mean five outer folds and four possible
inner splits, of which one is evaluated per outer fold. Explicit validation
settings override this automatic policy.

For nested candidates, the reported validation score is the mean of the evaluated
inner scores. Each outer partition selects its training duration using inner
validation, refits on all outer-training rows, and predicts the held-out outer
rows. Ensembles use these outer predictions and optimize the **mean outer-fold
metric**, rather than a metric computed once on pooled predictions.

Greedy ensembling runs up to 30 rounds. Adding a new member requires a 1% relative
error reduction; for AUC, error is `1 - AUC`. Existing members can receive weight
updates without that admission threshold, and ties prefer existing members.
There is no per-family model cap. Outer scores also select the final standalone
model versus ensemble. Keep a separate test set for the final evaluation.

For new rows, classic and neural models average their outer refits. Kumo and
TabICLv2 instead predict using a context containing all training rows. The
default TFM search checks Kumo Large with 16 estimators, then Medium and Small
with 8 each; TabICLv2 uses 8 estimators. Explicit configurations remain available,
and hardware, memory, and the shared time budget constrain which candidates finish.
Stacking is disabled on the nested path.

### Keep related rows together

For repeated measurements of the same machine, customer, or subject, use grouped
validation. Pass split indices relative to your training rows:

```python
from sklearn.model_selection import GroupKFold

folds = list(GroupKFold(n_splits=3).split(X_train, y_train, groups=train_groups))
grouped_model = AutoML(
    results_path="AutoML_Grouped",
    validation_strategy={"validation_type": "custom"},
    golden_features=False,
    feature_discovery=False,
)
grouped_model.fit(X_train, y_train, cv=folds)
```

Reserve a separate group-safe test set before this step.
[Run the complete grouped or time-ordered example](https://supervised.mljar.com/features/custom-validation/).

### Use your own metric

Pass a function accepting targets, predictions, and optional sample weights.
AutoML minimizes its result:

```python
import numpy as np

def underprediction_cost(y_true, y_predicted, sample_weight=None):
    error = np.asarray(y_true).ravel() - np.asarray(y_predicted).ravel()
    cost = np.where(error > 0, 2 * error, -error)
    return np.average(cost, weights=sample_weight)

custom_model = AutoML(
    results_path="AutoML_CustomMetric",
    ml_task="regression",
    eval_metric=underprediction_cost,
)
```

This example gives underestimates twice the cost of equal-sized overestimates.
For a score where higher is better, return its negative value.
[Custom metric guide](https://supervised.mljar.com/features/custom-eval-metric/) ·
[Full API reference](https://supervised.mljar.com/api/)

## Examples

Start with a question similar to yours. Each tutorial includes a standalone
script, a notebook, dataset attribution, measured results, and real reports.

| Predict a number from a CSV | Predict which customers may leave |
| --- | --- |
| [![Measured versus predicted concrete strength on held-out mixture groups.](docs/docs/assets/concrete-strength/predicted-vs-measured.svg)](https://supervised.mljar.com/tutorials/concrete-strength/) | [![Baseline and AutoML confusion matrices for held-out customers at threshold 0.5.](docs/docs/assets/customer-churn/confusion-matrix.svg)](https://supervised.mljar.com/tutorials/customer-churn/) |
| **Start here · Engineering · Regression** | **Start here · Business · Classification** |
| Estimate concrete strength from ingredients and age. Learn to measure error in MPa and keep related measurements together. | Estimate churn probabilities from service usage. Understand missed customers, false alarms, and a fixed decision threshold. |
| [Read the tutorial](https://supervised.mljar.com/tutorials/concrete-strength/) · [Script](examples/scripts/concrete_strength.py) · [Notebook](examples/notebooks/concrete_strength.ipynb) | [Read the tutorial](https://supervised.mljar.com/tutorials/customer-churn/) · [Script](examples/scripts/customer_churn.py) · [Notebook](examples/notebooks/customer_churn.ipynb) |

Both scripts and notebooks passed on Python 3.11 and 3.12 with published
`mljar-supervised==1.4.0b1`. Their tutorials record the environments, evaluation
protocols, runtime, memory measurements, and reload checks. Results from one
historical split are not promises about another dataset or machine.

[Browse the gallery and advanced guides](https://supervised.mljar.com/examples/).

## Installation

Install the base package or add the extras needed for your workflow. Recorded
tutorial results retain their original 1.4.0b1 version and environment details.

| Install 1.4.1 | Additional capabilities |
| --- | --- |
| `python -m pip install 'mljar-supervised==1.4.1'` | Standard algorithms, reports, and feature discovery |
| `python -m pip install 'mljar-supervised[realmlp]==1.4.1'` or `'mljar-supervised[tabm]==1.4.1'` | Shared RealMLP/TabM backend dependencies |
| `python -m pip install 'mljar-supervised[tfm]==1.4.1'` | Kumo/TabICLv2 backend; weights download on first use |
| `python -m pip install 'mljar-supervised[apps]==1.4.1'` | Runtime for generated prediction apps |
| `python -m pip install 'mljar-supervised[all]==1.4.1'` | All optional model backends |
| `python -m pip install 'mljar-supervised[all,apps]==1.4.1'` | Optional model backends and app runtime |

The package requires Python 3.11+. Local Linux CPU checks passed on 3.13 and
3.14; that does not establish support for every platform, CUDA build, or
free-threaded interpreter. See the [compatibility checks](tests/README.md#python-compatibility)
and their CI results before choosing a release environment.

For Torch-based extras, choose a compatible CPU or CUDA PyTorch build first.
See the [installation guide](https://supervised.mljar.com/install/) for exact commands, aliases,
platform limitations, and native-runtime compatibility checks. The base package
does not require Torch or Mercury. Conda-forge releases are maintained separately.

## FAQ

- **How do I save and reload?** Models are saved in `results_path`. Keep the
  complete directory; see [save and load](https://supervised.mljar.com/features/save-and-load-models/).
- **Can I choose classification or regression explicitly?** Set `ml_task`.
  See the [API reference](https://supervised.mljar.com/api/) for supported values.
- **How do I identify probability columns?** Use `predict_all()` to inspect the
  class-labelled prediction columns. Their order matches `predict_proba()`;
  `predict_all()` also includes the predicted label.
- **How is tuning configured?** See [AutoML stages](https://supervised.mljar.com/features/automl/)
  and the [API reference](https://supervised.mljar.com/api/), including `optuna_init_params` for
  reusing Optuna parameters.

## Documentation

[Documentation website](https://supervised.mljar.com/) ·
[Example gallery](https://supervised.mljar.com/examples/) · [API reference](https://supervised.mljar.com/api/) ·
[Get help](https://supervised.mljar.com/get_help/) · [Release notes](release.md) · [Report an issue](https://github.com/mljar/mljar-supervised/issues)

<a id="demo"></a>

For a walkthrough with real outputs, follow the
[concrete-strength tutorial](https://supervised.mljar.com/tutorials/concrete-strength/) or
[customer-churn tutorial](https://supervised.mljar.com/tutorials/customer-churn/).

## Contributing

Read the [contribution guide](https://supervised.mljar.com/contributing/) and
[test instructions](tests/README.md). Thanks to everyone who has
[contributed](https://github.com/mljar/mljar-supervised/graphs/contributors).

## Cite

If you use MLJAR AutoML in your research, please cite:

```bibtex
@inproceedings{plonska2026mljar,
  title     = {{MLJAR AutoML}: Transparent and Fairness-Aware {AutoML} for Tabular Data with Automatic Documentation},
  author    = {P{\l}o{\'n}ska, Aleksandra and P{\l}o{\'n}ski, Piotr},
  booktitle = {Proceedings of the Fifth International Conference on Automated Machine Learning},
  series    = {Proceedings of Machine Learning Research},
  publisher = {PMLR},
  year      = {2026},
  note      = {To appear},
  url       = {https://openreview.net/forum?id=MeGWjXDu0q}
}
```

## License

MLJAR AutoML is available under the [MIT license](LICENSE). Example datasets and
optional model weights have their own licenses, documented with their sources.

Built on the shoulders of giants. Meet the projects and people behind AutoML in
our [Credits](docs/docs/acknowledgments.md).

## Commercial support

For implementation or commercial support, [contact MLJAR](https://mljar.com/contact/).

## MLJAR

Created by [MLJAR](https://mljar.com/). Explore
[MLJAR Studio](https://mljar.com/studio/) for a conversational notebook interface.
