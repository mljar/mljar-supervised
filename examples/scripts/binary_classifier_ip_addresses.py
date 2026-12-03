"""Train on raw IP addresses with MLJAR AutoML 1.4.0, then reload.

Install: python -m pip install 'mljar-supervised==1.4.0'
Run: python binary_classifier_ip_addresses.py --results-path AutoML_IP
Use a new directory for training, or --evaluate-only to check a completed run.
This synthetic example demonstrates preprocessing; it is not a benchmark.
"""

import argparse
from importlib.metadata import version
import json
import platform
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from supervised import AutoML


def main(results_path, evaluate_only=False):
    results_path = Path(results_path).resolve()
    if not evaluate_only and results_path.exists():
        raise FileExistsError("Use a new results directory, or --evaluate-only.")
    # Synthetic labels depend on address components, purely for demonstration.
    rows = 128
    X = pd.DataFrame(
        {
            "client_ip": [
                f"192.0.2.{i}" if i % 2 == 0 else f"2001:db8::{i:x}"
                for i in range(1, rows + 1)
            ],
            "request_count": [(i * 7) % 50 + 1 for i in range(1, rows + 1)],
        }
    )
    y = pd.Series([int(i > rows // 2) for i in range(1, rows + 1)])
    X.loc[[9, 89], "client_ip"] = None

    print("Training input (first 10 rows, with target):")
    print(X.assign(target=y).head(10).fillna("<missing>").to_string(index=False))

    if evaluate_only:
        automl = AutoML(results_path=str(results_path))
    else:
        automl = AutoML(
            results_path=str(results_path),
            algorithms=["Decision Tree"],
            total_time_limit=30,
            train_ensemble=False,
            stack_models=False,
            golden_features=False,
            features_selection=False,
            kmeans_features=False,
            start_random_models=1,
            hill_climbing_steps=0,
            explain_level=0,
            n_jobs=1,
            verbose=0,
        )
        automl.fit(X.copy(), y.copy())

    new_data = pd.DataFrame(
        {
            "client_ip": ["192.0.2.200", "2001:db8::c8", None],
            "request_count": [12, 7, 3],
        }
    )
    print("Prediction input:")
    print(new_data.fillna("<missing>").to_string(index=False))
    predictions = automl.predict(new_data.copy())
    probabilities = automl.predict_proba(new_data.copy())[:, 1]
    example = results_path / "example"
    example.mkdir(exist_ok=True)
    new_data.to_csv(example / "prediction-input.csv", index=False)
    output = new_data.assign(prediction=predictions, probability_1=probabilities)
    output.to_csv(example / "predictions.csv", index=False)
    print(output.fillna("<missing>").to_string(index=False))

    # Reload in a fresh interpreter, using the same installed package.
    reload_code = """import pandas as pd, sys
from supervised import AutoML
model = AutoML(results_path=sys.argv[1])
X = pd.read_csv(sys.argv[2])
pd.DataFrame({"prediction": model.predict(X.copy()),
              "probability_1": model.predict_proba(X.copy())[:, 1]}).to_csv(sys.argv[3], index=False)
"""
    subprocess.run([sys.executable, "-c", reload_code, str(results_path),
                    str(example / "prediction-input.csv"), str(example / "reloaded.csv")],
                   cwd=results_path, check=True)
    reloaded = pd.read_csv(example / "reloaded.csv")
    np.testing.assert_array_equal(predictions, reloaded.prediction)
    np.testing.assert_allclose(probabilities, reloaded.probability_1, atol=1e-12, rtol=1e-12)
    params = json.loads((results_path / "params.json").read_text())
    summary = {
        "version": version("mljar-supervised"), "python": platform.python_version(),
        "platform": platform.platform(), "training_rows": len(X),
        "prediction_rows": len(new_data), "selected_model": params["best_model"],
        "cpu_threads": 1, "training_budget_seconds": 30,
        "prediction_labels_match_after_reload": True,
        "probability_max_absolute_difference": float(np.max(np.abs(probabilities - reloaded.probability_1))),
        "packages": {p: version(p) for p in ("mljar-supervised", "numpy", "pandas", "scikit-learn")},
    }
    (example / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print("Labels and probabilities match after fresh-process reload.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-path", type=Path, default=Path("AutoML_IP"))
    parser.add_argument("--evaluate-only", action="store_true", help="Check a saved model without fitting.")
    args = parser.parse_args()
    main(args.results_path, args.evaluate_only)
