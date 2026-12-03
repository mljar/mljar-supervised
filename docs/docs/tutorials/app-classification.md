---
title: "Build a Classification Prediction Web App"
description: "Export a saved Titanic classifier as a Mercury app. Check a single prediction, upload a CSV, and download the scored rows."
social:
  cards_layout: default/variant
---

# Share a classification model as an app

Turn the saved model from the [Titanic tutorial](titanic.md) into a local web app.
You can change a passenger's inputs in a form or score several rows from a CSV.
Exporting the app uses the fitted models; it does not train them again.

## 1. Prepare the model and runtime

Use Python 3.11–3.14 and install the app runtime in the same environment as AutoML:

```bash
python -m pip install "mljar-supervised[apps]==1.4.0"
```

Complete the [Titanic tutorial](titanic.md) first, or reuse its existing
`AutoML_Titanic/automl` directory. Keep that whole directory, including the
ensemble's member models. The tutorial uses seven inputs and a ticket-grouped
held-out test set; see that page for data provenance and model evaluation.

## 2. Export the app

Run this from the folder containing `AutoML_Titanic`:

<!-- app-export:start -->
```python
from supervised import AutoML

model = AutoML(results_path="AutoML_Titanic/automl")
model.app(path="Titanic_App", title="Titanic prediction demo")
```
<!-- app-export:end -->

Use a new output directory. `Titanic_App` contains the single-prediction and
batch notebooks, runtime support files, and `automl.zip` with the selected model
and its dependencies. Keep these files together.

Alternatively, [download the export script](../assets/prediction-apps/create_prediction_app.py)
and run:

```bash
python create_prediction_app.py AutoML_Titanic/automl --output Titanic_App --title "Titanic prediction demo"
```

On another machine or in a new environment, install the generated
`Titanic_App/requirements.txt` before starting Mercury. It records the prediction
runtime dependencies for this model.

## 3. Open it locally

```bash
mercury --ip=127.0.0.1 --port=8000 --working-dir=Titanic_App
```

Open `http://127.0.0.1:8000` and choose **Single Prediction Dashboard**. Leave the
terminal running while you use the app. Press **Ctrl+C** there to stop it.

![Titanic single-prediction app with passenger inputs, predicted label, and probabilities.](../assets/prediction-apps/classification-single.png)

Change the sidebar inputs and wait for the result to refresh. `Pclass`
uses the tutorial's names (`First`, `Second`, `Third`); `Embarked` uses `C`, `Q`,
or `S`. The target labels are **0: did not survive** and **1: survived**.
**Top probability** is the largest class probability. The prediction table
shows both probabilities; the saved decision threshold determines the label.

This is a historical-data demonstration, not a model for decisions about people.
The predicted label uses the saved model's decision threshold; it need not be
0.5. The Titanic tutorial's fixed-0.5 test evaluation is a separate calculation.

## 4. Score a CSV

Return to **Notebooks** and choose **Batch Prediction**. Upload this
[five-row sample CSV](../assets/prediction-apps/classification-sample.csv) and wait
for the results. Use **Download predictions** to save the scored rows.

![Titanic batch app showing the uploaded rows and downloadable predictions.](../assets/prediction-apps/classification-batch.png)

Your CSV must contain these column names:

```text
Pclass,Sex,Age,SibSp,Parch,Fare,Embarked
```

Do not include the target to make a prediction. Column order can differ; extra
columns are retained in the output. The generated app reports missing required
columns. Keep values and units consistent with training.

## What was checked

These screenshots use the saved Titanic **1.4.0** ensemble, exported with
**1.4.0** and run locally with **Mercury 3.2.12**, Python **3.11.10**, on Linux.
The app's default form prediction and all **179 held-out rows** matched the
original model within `1e-10`. CSV download round trips and the missing-column
message were also checked. No models were retrained or publicly deployed.

[Verification evidence](../assets/prediction-apps/evidence.json) records the
runtime versions, source models, screenshots, and browser checks. These are app
consistency checks; they do not provide a new estimate of predictive accuracy.

For deployment options and workspace details, see [Prediction apps](../features/apps.md).
For a numeric output, follow the [regression app walkthrough](app-regression.md).
