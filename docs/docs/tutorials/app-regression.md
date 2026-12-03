---
title: "Build a Regression Prediction Web App"
description: "Export a saved California Housing model as a Mercury app for single predictions and batch CSV scoring."
social:
  cards_layout: default/variant
---

# Share a regression model as an app

Use the California Housing model from [Getting started](../index.md) to create a
local prediction app. The target is a block group's median house value in US
dollars, not the sale price of an individual property.

## 1. Prepare the model and runtime

Use Python 3.11–3.14 and install the app runtime:

```bash
python -m pip install "mljar-supervised[apps]==1.4.0"
```

Run the [Getting started script](../assets/getting-started/getting_started_housing.py)
in a new working folder, or reuse the resulting `AutoML_Housing` directory.
The example uses a 5,000-row subset, a separate test split, two CPU threads, and a
120-second training budget. Its report contains the evaluation results.

## 2. Export the app

From the folder containing `AutoML_Housing`:

<!-- app-export:start -->
```python
from supervised import AutoML

model = AutoML(results_path="AutoML_Housing")
model.app(path="Housing_App", title="California Housing prediction demo")
```
<!-- app-export:end -->

Use a new output directory. This packages the fitted model and creates the app's
notebooks; it does not repeat training. Keep the complete `Housing_App` folder.

Alternatively, [download the export script](../assets/prediction-apps/create_prediction_app.py):

```bash
python create_prediction_app.py AutoML_Housing --output Housing_App --title "California Housing prediction demo"
```

On another machine or in a new environment, install the generated
`Housing_App/requirements.txt` before starting Mercury. It records the prediction
runtime dependencies for this model.

## 3. Open it locally

```bash
mercury --ip=127.0.0.1 --port=8000 --working-dir=Housing_App
```

Open `http://127.0.0.1:8000`, then choose **Single Prediction Dashboard**. If
another app is using port 8000, stop it first or use a different port.

![California Housing single-prediction app showing its eight inputs and predicted value.](../assets/prediction-apps/regression-single.png)

Change a sidebar input and wait for the result to refresh. **Predicted value** uses the target
units from training. The Getting started script multiplies the original target
by 100,000, so this app returns dollars without another conversion.

| Input | Meaning |
| --- | --- |
| `MedInc` | Median income, in the dataset's units of $10,000 |
| `HouseAge` | Median house age, in years |
| `AveRooms`, `AveBedrms` | Average rooms and bedrooms per household |
| `Population` | Block-group population |
| `AveOccup` | Average household occupancy |
| `Latitude`, `Longitude` | Geographic coordinates, in degrees |

These are area-level measurements. Use the same definitions when entering new
rows; a single house's room count is not a substitute for `AveRooms`.

## 4. Score a CSV

Return to **Notebooks**, choose **Batch Prediction**, and upload the
[five-row sample CSV](../assets/prediction-apps/regression-sample.csv). Wait for
the results and choose **Download predictions**.

![California Housing batch app with scored rows and a download button.](../assets/prediction-apps/regression-batch.png)

Use these input column names:

```text
MedInc,HouseAge,AveRooms,AveBedrms,Population,AveOccup,Latitude,Longitude
```

The output keeps your input columns and adds `prediction`. Extra CSV columns are
retained; missing required columns produce an error message. You do not need the
target values to make predictions. Scroll the table horizontally to see the
`prediction` column, as shown in the screenshot.

Leave the terminal running while you use the app. Press **Ctrl+C** to stop it.

## What was checked

The screenshots use the saved Getting started **1.4.0** LightGBM model. The app
was exported with **1.4.0** and run locally with **Mercury 3.2.12**, Python
**3.11.10**, on Linux. Its default form prediction and all **1,000 held-out rows**
matched the original model within `1e-10`. CSV download round trips and the
missing-column message were checked too. No models were retrained or publicly
deployed.

[Verification evidence](../assets/prediction-apps/evidence.json) records versions,
source models, and browser checks. A successful export preserves predictions;
it does not improve the model or establish accuracy on new locations.

See [Prediction apps](../features/apps.md) for deployment options, or try the
[classification app walkthrough](app-classification.md).
