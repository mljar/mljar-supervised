---
title: "Model Evaluation Reports and Leaderboards"
description: "Read MLJAR AutoML leaderboards and individual model reports. Open HTML reports, inspect validation metrics, and reuse structured results."
---
# Read your AutoML report

The report shows which models were trained, how they scored, and which one
AutoML selected. Start with the leaderboard, then click a row to inspect a model.

[Open the example report](../assets/report-guide/report.html){ .md-button .md-button--primary }

The example uses scikit-learn's breast-cancer dataset: 455 training rows and
114 separate test rows. It displays saved RC21 models using the report design
shipped in **1.4.0**.

## 1. Compare models

[![AutoML leaderboard with three summary cards, nine model rows, AUC scores and training times. Ensemble is marked Best.](../assets/report-guide/leaderboard.png)](../assets/report-guide/report.html)

- **Best model** is the model AutoML selected for predictions. It may be an ensemble.
- **AUC** is the validation score in this classification example; higher is better.
  Regression reports can show RMSE, where lower is better.
- **Train time** helps you compare the cost of fitting each candidate.

Click anywhere on a model row to open its report. An ensemble combines predictions
from selected models; its report lists their weights.

These are **validation scores**, used during model selection. Evaluate your
chosen model on a separate test set to measure performance on new data.

## 2. Inspect a model

[![LightGBM model report showing AUC, validation method, training time, model settings and the three nested-validation steps.](../assets/report-guide/model.png)](../assets/report-guide/model.png)

The top cards summarize the score, validation method and training time.
**Hyperparameters** are the settings used to train this model.
**Validation** explains how rows were split and predictions were checked.
Expand **Validation details** for split settings and a downloadable audit.

With nested validation, the headline score is the average outer-fold score;
inner scores guide the search for model settings. An outer fold is a group of
rows left out when fitting its model. [See the validation rules](modes.md#automatic-validation-in-compete).

Further down, classification reports include a confusion matrix and metric
details. Check the threshold shown beside each classification metric:
different thresholds can produce different counts and scores. Detailed metrics
computed from combined validation predictions can also differ from the average
fold score at the top.

Use **Back to leaderboard** to compare another model. Available explanation
plots depend on the algorithm and `explain_level`; see [explainability](explain.md).

## Open your own report

After running the [customer-churn tutorial](../tutorials/customer-churn.md), load
the saved run and create the HTML report:

```python
from supervised import AutoML

model = AutoML(results_path="AutoML_CustomerChurn/automl")
model.report()
```

Open `AutoML_CustomerChurn/automl/README.html` in a browser. In a notebook, leave
`model.report()` as the last expression in a cell to display it. Click a model
row to inspect its settings, validation metrics, and available explanations.
Generating a report from a completed saved run does not retrain its models.

Near the bottom of the leaderboard, **Candidate validation** explains candidates
that could not fit, and **Time budgets** lists candidates stopped or skipped for
time. Budget skips are not training errors.

## Use report data in Python

`report_structured()` provides text or data for analysis tools and LLM workflows.
Using the loaded `model` above:

```python
markdown_report = model.report_structured()
payload = model.report_structured(format="dict")
payload_json = model.report_structured(format="json")
```

Each call creates or updates `report_structured.json` in the results directory.
The default output is Markdown text. For one model, pass its exact saved name:

```python
detailed = model.report_structured(model_name="3_Linear")
print(detailed)
```

`3_Linear` exists in the recorded churn tutorial; use a name from your own
leaderboard for another run. A selected-model report includes detailed metrics,
available feature-importance summaries, and fairness details when present.

## Keep the saved model artifacts

Reports help explain the result, but they are not a substitute for the model
files. Preserve the complete results directory for prediction and reload,
including preprocessing and ensemble dependencies. See
[saving and loading](save-and-load-models.md).

For complete training examples, follow the
[concrete-strength](../tutorials/concrete-strength.md) or
[customer-churn](../tutorials/customer-churn.md) tutorial. Both include measured **1.4.0** runs, current report screenshots,
and separate held-out test results.
