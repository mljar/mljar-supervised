"""Regenerate the recorded Housing SHAP summary from its saved LightGBM model.

Run from the checkout with PYTHONPATH=. and the original dataset in sklearn's
cache. This script never fits a model or writes into the source run.
"""

import argparse
import hashlib
import json
from pathlib import Path
import shutil

import lightgbm as lgb
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split

from supervised.utils.shap import PlotSHAP

ROOT = Path(__file__).resolve().parents[2]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=ROOT / "performance-results/docs-housing-140-20261202/AutoML_Housing")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run, output = args.run.resolve(), args.output.resolve()
    if output == run or run in output.parents:
        parser.error("Output must be outside the saved run.")
    model_dir = run / "4_Default_LightGBM"
    before = {str(p.relative_to(run)): digest(p) for p in run.rglob("*") if p.is_file()}
    framework = json.loads((model_dir / "framework.json").read_text())
    preprocessing = framework["preprocessing"][0]
    assert preprocessing["params"]["columns_preprocessing"] == {}, "Expected untransformed Housing inputs"
    scale_y = preprocessing["scale_y"]
    assert scale_y["scale_method"] == "scale_normal"

    X, y = fetch_california_housing(return_X_y=True, as_frame=True, download_if_missing=False)
    X, _, y, _ = train_test_split(X, y, train_size=5000, random_state=42)
    X_train, _, y_train, _ = train_test_split(X, y * 100_000, test_size=0.2, random_state=42)
    indices = np.load(run / "split_validation_indices.npy")
    X_validation = X_train.iloc[indices]
    y_validation = y_train.iloc[indices]
    assert len(X_validation) == 1000  # All validation rows were explained; no resampling.
    booster = lgb.Booster(model_file=str(model_dir / "learner_fold_0.lightgbm"))
    predictions = booster.predict(X_validation, num_threads=2)
    predictions = predictions * scale_y["scale"][0] + scale_y["mean"][0]
    saved_predictions = pd.read_csv(model_dir / "predictions_validation.csv")
    # Prediction exports are sorted by row index; SHAP used the split's order.
    export_order = np.argsort(indices)
    np.testing.assert_allclose(y_validation.iloc[export_order], saved_predictions["target"], rtol=1e-12)
    np.testing.assert_allclose(predictions[export_order], saved_predictions["prediction"], rtol=1e-12)

    values = shap.TreeExplainer(booster).shap_values(X_validation)
    expected = pd.read_csv(model_dir / "learner_fold_0_shap_importance.csv").set_index("feature")
    np.testing.assert_allclose(np.abs(values).mean(axis=0), expected.loc[X_validation.columns, "shap_importance"], rtol=1e-10)
    output.mkdir(parents=True, exist_ok=True)
    shutil.copy2(model_dir / "learner_fold_0_shap_summary.png", output / "original_shap_summary.png")
    # Deliberately leave an unrelated plot active, reproducing the original trigger.
    unrelated, ax = plt.subplots()
    ax.barh([0, 1], [99, 88])
    try:
        PlotSHAP.summary(values, X_validation, output, "learner_fold_0", None)
        assert plt.fignum_exists(unrelated.number)
        assert [p.get_width() for p in ax.patches] == [99, 88]
    finally:
        plt.close(unrelated)
    actual = pd.read_csv(output / "learner_fold_0_shap_importance.csv").set_index("feature")
    pd.testing.assert_frame_equal(actual, expected, rtol=1e-10, atol=1e-12)
    after = {str(p.relative_to(run)): digest(p) for p in run.rglob("*") if p.is_file()}
    assert before == after, "Saved run changed during regeneration"
    audit = {
        "method": "Recomputed SHAP from the unchanged saved model and all 1000 recorded validation rows; no fitting.",
        "source_run": str(run), "training_version": "1.4.0",
        "plotting_source_sha256": digest(ROOT / "supervised/utils/shap.py"),
        "model_sha256": digest(model_dir / "learner_fold_0.lightgbm"),
        "summary_sha256": digest(output / "learner_fold_0_shap_summary.png"),
        "validation_rows": len(indices), "features": X_validation.shape[1],
        "saved_predictions_match": True, "saved_importances_match": True,
        "source_run_unchanged": True, "unrelated_figure_preserved": True,
        "versions": {"shap": shap.__version__, "matplotlib": matplotlib.__version__, "lightgbm": lgb.__version__},
    }
    (output / "audit.json").write_text(json.dumps(audit, indent=2) + "\n")
    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    main()
