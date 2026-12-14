"""Render vector README previews from saved tutorial results, without training."""
import argparse
import hashlib
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import ConfusionMatrixDisplay

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("run", type=Path, help="Recorded docs-tutorials run directory")
args = parser.parse_args()
assets = Path(__file__).resolve().parents[2] / "docs/docs/assets"

concrete = args.run / "concrete_strength"
metrics = json.loads((concrete / "run/metrics.json").read_text())
data_path = concrete / "data.csv"
assert hashlib.sha256(data_path.read_bytes()).hexdigest() == metrics["dataset_sha256"]
data = pd.read_csv(data_path)
saved = pd.read_csv(concrete / "run/test_predictions.csv")
# Recover labels by source row, avoiding index alignment in the saved CSV.
measured = data.loc[saved["source_row"], "Concrete compressive strength"].to_numpy()
predicted = saved["predicted_strength_mpa"].to_numpy()
assert len(measured) == metrics["test_rows"]
np.testing.assert_allclose(np.mean(np.abs(measured - predicted)), metrics["automl_mae_mpa"])
fig, ax = plt.subplots(figsize=(6, 5), layout="constrained")
ax.scatter(measured, predicted, s=20, alpha=0.65)
low, high = min(measured.min(), predicted.min()), max(measured.max(), predicted.max())
ax.plot([low, high], [low, high], color="black", linestyle="--", label="Perfect prediction")
ax.set(xlabel="Measured strength (MPa)", ylabel="Predicted strength (MPa)",
       title="Concrete strength: held-out mixture groups")
ax.legend()
fig.savefig(assets / "concrete-strength/predicted-vs-measured.svg", facecolor="white")
plt.close(fig)

metrics = json.loads((args.run / "customer_churn/run/metrics.json").read_text())
fig, axes = plt.subplots(1, 2, figsize=(9, 4), layout="constrained")
for ax, (name, result) in zip(axes, metrics["scores"].items()):
    matrix = np.array(result["confusion_matrix"])
    assert matrix.sum() == metrics["test_rows"]
    ConfusionMatrixDisplay(matrix, display_labels=["Stayed", "Churned"]).plot(
        ax=ax, colorbar=False, cmap="Blues")
    ax.set_title(f"{name.title()} · threshold {metrics['threshold']}")
fig.savefig(assets / "customer-churn/confusion-matrix.svg", facecolor="white")
plt.close(fig)
print("Rendered both tutorial previews; saved scores verified. No models trained.")
