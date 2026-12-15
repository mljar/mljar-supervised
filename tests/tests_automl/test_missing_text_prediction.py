import json

import numpy as np
import pandas as pd

from supervised import AutoML


def test_perform_keeps_text_model_when_first_prediction_row_is_missing(tmp_path):
    frame = pd.DataFrame(
        {"text": [f"{'apple' if i % 2 else 'orange'} document {i}" for i in range(240)]}
    )
    frame.loc[0, "text"] = None
    target = np.arange(len(frame)) % 2
    path = tmp_path / "automl"
    model = AutoML(
        results_path=str(path),
        mode="Perform",
        algorithms=["Linear"],
        total_time_limit=30,
        n_jobs=1,
        explain_level=0,
        verbose=0,
        train_ensemble=False,
        stack_models=False,
        golden_features=False,
        features_selection=False,
        feature_discovery=False,
        kmeans_features=False,
        start_random_models=1,
        hill_climbing_steps=0,
        max_single_prediction_time=60,
        validation_strategy={
            "validation_type": "kfold",
            "k_folds": 2,
            "shuffle": True,
            "stratify": True,
        },
    )
    model.fit(frame, target)
    framework = json.loads((path / "1_Linear" / "framework.json").read_text())
    assert all(p.get("text_transforms") for p in framework["preprocessing"])
    missing = pd.DataFrame({"text": [None, None]})
    predictions = model.predict_proba(missing)
    assert predictions.shape == (2, 2)
    assert np.isfinite(predictions).all()
    np.testing.assert_allclose(predictions.sum(axis=1), 1.0)
    restored = AutoML(results_path=str(path), verbose=0)
    np.testing.assert_allclose(predictions, restored.predict_proba(missing))
    np.testing.assert_allclose(
        predictions[:1], restored.predict_proba(missing.iloc[:1])
    )
    assert not (path / "errors.md").exists()
