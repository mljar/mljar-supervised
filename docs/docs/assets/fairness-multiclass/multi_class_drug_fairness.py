"""Fairness tutorial: Drug consumption (Cannabis), published mljar-supervised==1.4.0.

CPU example: 120-second training budget, two threads, held-out evaluation.
Run in a new output directory; see the tutorial for metric definitions.
"""

import argparse
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import platform
import subprocess
import sys
import time
from urllib.request import urlopen

import numpy as np
import pandas as pd
from sklearn.datasets import fetch_california_housing
from sklearn.metrics import accuracy_score, log_loss, mean_absolute_error, roc_auc_score
from sklearn.model_selection import train_test_split
from supervised import AutoML
from threadpoolctl import threadpool_limits


def download_csv(path, url, expected_sha256):
    """Use a pinned source snapshot; do not silently accept a changed dataset."""
    path = Path(path)
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        with urlopen(url, timeout=60) as response:
            path.write_bytes(response.read())
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected_sha256:
        raise ValueError(f"Dataset checksum mismatch: {path}")
    return pd.read_csv(path, na_values="?")


def ratio(values):
    maximum = max(values)
    return round(float(min(values) / maximum), 4) if maximum > 0 else None


def evaluate_groups(y, predictions, groups, task):
    """Evaluate held-out rows only; no model or threshold is chosen here."""
    rows = []
    for group in sorted(groups.unique()):
        mask = groups.to_numpy() == group
        row = {"group": str(group), "rows": int(mask.sum())}
        if task == "regression":
            row["mae"] = float(mean_absolute_error(np.asarray(y)[mask], predictions[mask]))
        else:
            for label in sorted(y.unique()):
                row[f"selection_rate_{label}"] = float(np.round(np.mean(predictions[mask] == label), 4))
        rows.append(row)
    if task == "regression":
        ratios = {"group_loss_ratio": ratio([r["mae"] for r in rows])}
    else:
        labels = [1] if task == "binary_classification" else sorted(y.unique())
        ratios = {str(label): ratio([r[f"selection_rate_{label}"] for r in rows]) for label in labels}
    return {"groups": rows, "ratios": ratios}


def save_evidence(output, automl, X_test, y_test, S_test, task, dataset, data_hash,
                  train_indices, budget, fit_seconds, predictions, probabilities):
    """Save reproducibility details and check loading in a fresh Python process."""
    params = json.loads((output / "automl/params.json").read_text())
    policy = params["validation_strategy"]
    assert policy["k_folds"] == 8 and "nested_cv" not in policy, policy
    # Read the saved training leaderboard, including its validation fairness fields.
    leaderboard = pd.read_csv(output / "automl/leaderboard.csv")
    selected = leaderboard.loc[leaderboard["name"] == params["best_model"]].iloc[0]
    selected = json.loads(selected.to_json(double_precision=15))
    X_test.to_csv(output / "test_inputs.csv", index=False)
    comparison = X_test.copy()
    comparison["target"] = y_test.to_numpy()
    comparison["sensitive_group"] = S_test.iloc[:, 0].to_numpy()
    comparison["prediction"] = predictions
    comparison.to_csv(output / "test_predictions.csv", index=True, index_label="source_row")
    code = """import numpy as np, pandas as pd, sys
from supervised import AutoML
m = AutoML(results_path=sys.argv[1])
X = pd.read_csv(sys.argv[2])
p = m.predict(X) if sys.argv[4] == 'regression' else m.predict_proba(X)
np.save(sys.argv[3], p)
"""
    subprocess.run([sys.executable, "-c", code, str(output / "automl"),
                    str(output / "test_inputs.csv"), str(output / "reloaded.npy"), task], check=True)
    original = predictions if task == "regression" else probabilities
    reloaded = np.load(output / "reloaded.npy")
    np.testing.assert_allclose(original, reloaded, rtol=1e-10, atol=1e-10)
    held_out = evaluate_groups(y_test, predictions, S_test.iloc[:, 0], task)
    if task == "regression":
        held_out["mae"] = float(mean_absolute_error(y_test, predictions))
    else:
        held_out["log_loss"] = float(log_loss(y_test, probabilities))
        held_out["accuracy"] = float(accuracy_score(y_test, predictions))
        if task == "binary_classification":
            held_out["auc"] = float(roc_auc_score(y_test, probabilities[:, 1]))
    framework = json.loads((output / "automl" / params["best_model"] / "framework.json").read_text())
    summary = {
        "dataset": dataset, "version": version("mljar-supervised"),
        "commit": "41e3aa70c45c7f927fe68b11311ab72c0d718c62",
        "python": platform.python_version(), "platform": platform.platform(),
        "dataset_sha256": data_hash, "train_rows": len(train_indices),
        "test_rows": len(X_test), "features": list(X_test.columns),
        "cpu_threads": 2, "training_budget_seconds": budget,
        "fit_wall_seconds": fit_seconds, "validation_strategy": policy,
        "auto_cv_policy": params.get("auto_cv_policy"),
        "selected_validation_row": selected, "prediction_threshold": framework.get("threshold"),
        "held_out": held_out,
        "reload_max_absolute_difference": float(np.max(np.abs(original - reloaded))),
        "packages": {p: version(p) for p in ("mljar-supervised", "numpy", "pandas", "scikit-learn", "lightgbm")},
    }
    (output / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    (output / "split.json").write_text(json.dumps({"train": list(map(int, train_indices)),
                                                  "test": list(map(int, X_test.index))}, indent=2) + "\n")
    print(json.dumps(summary, indent=2))
    print(f"Open {output / 'automl/README.html'}")


def run(output, data_path, budget, evaluate_only=False):
    output = Path(output).resolve()
    if evaluate_only:
        previous = json.loads((output / "summary.json").read_text())
    else:
        output.mkdir(parents=True, exist_ok=False)  # Never overwrite an earlier run.
    # Step 1. Load inputs and define the group to compare.
    data = download_csv(data_path, "https://archive.ics.uci.edu/static/public/373/data.csv",
                        "145a0af23d90744950c77d3283ba02a44494cfd839d503eb2ae000f6986cd9e5")
    data_hash = hashlib.sha256(Path(data_path).read_bytes()).hexdigest()
    y = data["cannabis"].map({"CL0": "never_used", "CL1": "not_in_last_year",
                            "CL2": "not_in_last_year", "CL3": "used_in_last_year",
                            "CL4": "used_in_last_year", "CL5": "used_in_last_year",
                            "CL6": "used_in_last_year"})
    S = data[["gender"]].replace({0.48246: "Female", -0.48246: "Male"})
    # Use demographic/personality inputs, not other drug-use outcomes or the ID.
    X = data.loc[:, "age":"ss"].drop(columns="gender")
    strata = y + "_" + S["gender"]

    # Step 2. Reserve test rows before AutoML sees any labels.
    X_train, X_test, y_train, y_test, S_train, S_test = train_test_split(
        X, y, S, test_size=0.2, random_state=42, stratify=strata
    )

    # Step 3. Fairness uses ordinary 8-fold CV with automatic validation settings.
    if evaluate_only:
        automl = AutoML(results_path=str(output / "automl"))
        fit_seconds = previous["fit_wall_seconds"]
    else:
        automl = AutoML(
            results_path=str(output / "automl"),
            mode="Explain",
            algorithms=["Linear", "LightGBM"],
            total_time_limit=budget,
            n_jobs=2,
            explain_level=1,
            train_ensemble=False,
            eval_metric='logloss',
            fairness_metric='demographic_parity_ratio',
            fairness_threshold=0.8,
            random_state=42,
        )
        started = time.monotonic()
        with threadpool_limits(limits=2):
            automl.fit(X_train.copy(), y_train.copy(), sensitive_features=S_train.copy())
        fit_seconds = time.monotonic() - started

    # Step 4. Evaluate once on untouched rows, using the saved prediction rule.
    predictions = np.asarray(automl.predict(X_test.copy())).ravel()
    probabilities = automl.predict_proba(X_test.copy())
    automl.report()
    save_evidence(output, automl, X_test, y_test, S_test, 'multiclass_classification',
                  'Drug consumption (Cannabis)', data_hash, X_train.index, budget, fit_seconds,
                  predictions, probabilities)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("AutoML_multi_class_drug_fairness"))
    parser.add_argument("--data", type=Path, default=Path("data/multi_class_drug_fairness.csv"),
                        help="Pinned CSV cache; unused for California Housing.")
    parser.add_argument("--budget", type=int, default=120)
    parser.add_argument("--evaluate-only", action="store_true", help="Re-evaluate an existing completed run; never fit again.")
    args = parser.parse_args()
    run(args.output, args.data, args.budget, args.evaluate_only)
