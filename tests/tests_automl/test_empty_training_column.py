import json

import numpy as np
import pandas as pd

from supervised import AutoML


def test_training_fold_with_no_observed_category_can_fit_and_reload(tmp_path):
    frame = pd.DataFrame(
        {"category": [None] * 40 + ["a", "b"] * 20, "signal": np.arange(80) % 2}
    )
    target = np.arange(80) % 2
    path = tmp_path / "automl"
    model = AutoML(
        results_path=str(path),
        algorithms=["Linear"],
        total_time_limit=30,
        n_jobs=1,
        explain_level=0,
        verbose=0,
        train_ensemble=False,
        feature_discovery=False,
        validation_strategy={"validation_type": "custom"},
    )
    model.fit(frame, target, cv=[(np.arange(40), np.arange(40, 80))])
    framework = json.loads((path / "1_Linear" / "framework.json").read_text())
    imputation = framework["preprocessing"][0]["missing_values"]
    assert any(
        p["fill_params"].get("category") == "_missing_value_" for p in imputation
    )
    predictions = model.predict_proba(frame.iloc[[0, 40, 41]])
    assert np.isfinite(predictions).all()
    restored = AutoML(results_path=str(path), verbose=0)
    np.testing.assert_allclose(
        predictions, restored.predict_proba(frame.iloc[[0, 40, 41]])
    )
    assert not (path / "errors.md").exists()
