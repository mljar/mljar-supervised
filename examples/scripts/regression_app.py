from pathlib import Path
import pandas as pd
from supervised.automl import AutoML

data_path = Path(__file__).resolve().parents[2] / "tests/data/housing_regression_missing_values_missing_target.csv"
df = pd.read_csv(data_path)
x_cols = [c for c in df.columns if c != "MEDV"]
X = df[x_cols]
y = df["MEDV"]

automl = AutoML(results_path="AutoML_1")
automl.fit(X, y)

df["predictions"] = automl.predict(X)
print("Predictions")
print(df[["MEDV", "predictions"]].head())

automl.local_app()
