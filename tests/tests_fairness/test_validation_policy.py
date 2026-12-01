import json

import numpy as np
import pandas as pd
import pytest
from sklearn.datasets import make_classification, make_regression

from supervised import AutoML
from supervised.ensemble import Ensemble
from supervised.exceptions import AutoMLException
from supervised.model_framework import ModelFramework


@pytest.mark.parametrize("mode", ["Explain", "Perform", "Compete", "Optuna"])
@pytest.mark.parametrize("rows", [240, 20000])
@pytest.mark.parametrize("task", ["binary_classification", "multiclass_classification", "regression"])
def test_fairness_auto_uses_fixed_ordinary_cv(mode, rows, task):
    y = pd.Series(np.arange(rows) if task == "regression" else np.arange(rows) % 3)
    if task == "binary_classification":
        y %= 2
    sensitive = pd.DataFrame({"group": np.arange(rows) % 2})
    model = AutoML(mode=mode, ml_task=task, total_time_limit=1)
    model._mode, model._ml_task = mode, task
    model._configure_auto_cv(y, sensitive_features=sensitive)
    strategy = model._get_validation_strategy()
    assert strategy == dict(validation_type="kfold", k_folds=8, repeats=1,
                            shuffle=True, random_seed=1906,
                            **({} if task == "regression" else {"stratify": True}))
    model._validation_strategy = strategy.copy()
    model._algorithms = ["Decision Tree"]
    model._total_time_limit = 1
    model.n_rows_in_, model.n_features_in_, model.n_classes = rows, 200, 20
    model._adjust_validation = False
    model._apply_constraints()
    assert model._validation_strategy == strategy
    assert not model._adjust_validation


@pytest.mark.parametrize("task,y,folds", [
    ("multiclass_classification", [0] * 60 + [1] * 35 + [2] * 5, 5),
    ("regression", [0., 1., 2.], 3),
])
def test_fairness_folds_respect_available_rows(task, y, folds):
    model = AutoML(mode="Compete", ml_task=task)
    model._mode, model._ml_task = "Compete", task
    model._configure_auto_cv(pd.Series(y), sensitive_features=pd.DataFrame({"group": ["A"] * len(y)}))
    strategy = model._get_validation_strategy()
    assert strategy["k_folds"] == folds
    assert "nested_cv" not in strategy


def test_fairness_rejects_an_infeasible_minority_class():
    model = AutoML(mode="Compete", ml_task="binary_classification")
    model._mode, model._ml_task = "Compete", "binary_classification"
    with pytest.raises(AutoMLException, match="at least two rows per class"):
        model._configure_auto_cv(pd.Series([0] * 19 + [1]),
                                 sensitive_features=pd.DataFrame({"group": ["A", "B"] * 10}))


def test_fairness_does_not_duplicate_rare_rows_before_splitting():
    X = pd.DataFrame({"row": range(100)})
    y = pd.Series([0] * 95 + [1] * 5)
    sensitive = pd.DataFrame({"group": ["A", "B"] * 50})
    weights = pd.Series(np.ones(100))
    model = AutoML(mode="Compete", ml_task="binary_classification")
    model._mode, model._ml_task = "Compete", "binary_classification"
    model._configure_auto_cv(y, sensitive_features=sensitive)
    model._validation_strategy = model._get_validation_strategy()
    originals = [frame.copy(deep=True) for frame in (X, y, sensitive, weights)]
    model._handle_drastic_imbalance(X, y, weights, sensitive)
    for frame, original in zip((X, y, sensitive, weights), originals):
        assert frame.equals(original)
    assert model._validation_strategy["k_folds"] == 5


def test_fairness_metric_without_sensitive_data_keeps_nested_policy():
    model = AutoML(mode="Compete", ml_task="binary_classification",
                   fairness_metric="demographic_parity_ratio")
    model._mode, model._ml_task = "Compete", "binary_classification"
    model._configure_auto_cv(pd.Series([0, 1] * 100))
    assert model._get_validation_strategy()["nested_cv"]["inner_folds"] == 8


@pytest.mark.parametrize("strategy", [
    {"validation_type": "custom"},
    {"validation_type": "kfold", "k_folds": 3, "shuffle": False},
    {"validation_type": "split", "train_ratio": 0.8},
])
def test_explicit_non_nested_fairness_validation_is_preserved(strategy):
    model = AutoML(mode="Compete", ml_task="binary_classification", validation_strategy=strategy)
    model._mode, model._ml_task = "Compete", "binary_classification"
    model._configure_auto_cv(pd.Series([0, 1] * 100), sensitive_features=pd.DataFrame({"group": ["A", "B"] * 100}))
    assert model._get_validation_strategy() == strategy


def test_explicit_nested_fairness_is_rejected_before_training(tmp_path):
    X, y = make_classification(n_samples=80, n_features=4, random_state=1906)
    model = AutoML(results_path=str(tmp_path / "nested"), mode="Compete",
                   algorithms=["Linear"], verbose=0,
                   validation_strategy=dict(validation_type="kfold", k_folds=8,
                       nested_cv=dict(outer_folds=8, inner_folds=8, evaluated_inner_folds=1)))
    with pytest.raises(AutoMLException, match="Fairness does not support nested validation"):
        model.fit(X, y, sensitive_features=pd.DataFrame({"group": ["A", "B"] * 40}))
    assert not model._models


@pytest.mark.parametrize("cls", [ModelFramework, Ensemble])
@pytest.mark.parametrize("fair", [False, True])
def test_fairness_eligibility_first_call_matches_cached_result(cls, fair):
    model = cls.__new__(cls)
    model._is_fair = None
    model.get_additional_metrics = lambda: {"fairness_metrics": {
        "group_a": {"is_fair": True}, "group_b": {"is_fair": fair},
        "fairness_optimization": {"step": 0},
    }}
    assert model.is_fair() is fair
    assert model.is_fair() is fair


@pytest.mark.parametrize("task", ["binary_classification", "multiclass_classification", "regression"])
def test_fairness_fit_ordinary_folds_metrics_and_reload(tmp_path, task):
    if task == "regression":
        X, y = make_regression(n_samples=240, n_features=4, noise=10, random_state=1906)
        metric, threshold = "group_loss_difference", 1e9
    else:
        X, y = make_classification(n_samples=240, n_features=4, n_informative=3,
                                  n_redundant=0, n_classes=3 if task == "multiclass_classification" else 2,
                                  random_state=1906)
        metric, threshold = "demographic_parity_difference", 1.1
    root = tmp_path / task
    sensitive = pd.DataFrame({"group": ["A", "B"] * 120})
    model = AutoML(results_path=str(root), mode="Compete", ml_task=task,
                   algorithms=["Linear", "Decision Tree"], total_time_limit=120,
                   fairness_metric=metric, fairness_threshold=threshold,
                   train_ensemble=True, stack_models=False,
                   start_random_models=1, hill_climbing_steps=0,
                   golden_features=False, features_selection=False, feature_discovery=False,
                   mix_encoding=False, kmeans_features=False, boost_on_errors=False,
                   verbose=0, explain_level=0, n_jobs=2)
    model.fit(X, y, sensitive_features=sensitive)
    assert model._validation_strategy["k_folds"] == 8
    assert "nested_cv" not in model._validation_strategy
    assert not list(root.glob("*/nested-validation.json"))
    assert len(list((root / "folds").glob("fold_*_validation_indices.npy"))) == 8
    assert {m.get_type() for m in model._models} >= {"Linear", "Decision Tree", "Ensemble"}
    for candidate in model._models:
        groups = [f"group__{label}" for label in range(3)] if task == "multiclass_classification" else ["group"]
        assert set(candidate.get_sensitive_features_names()) == set(groups)
        assert all(candidate.get_fairness_metric(group) is not None for group in groups)
        assert candidate.is_fair()
        if candidate.get_type() != "Ensemble":
            frame = candidate.get_validation_predictions()
            assert frame.index.get_level_values("validation_fold").nunique() == 8
            assert len(candidate.get_out_of_folds()) == len(y)
            assert len(candidate.learners) == 8
    params = json.loads((root / "params.json").read_text())
    assert params["auto_cv_policy"]["fairness_cv"] is True
    restored = AutoML(results_path=str(root))
    np.testing.assert_allclose(model.predict(X[:5]), restored.predict(X[:5]))
    assert "nested_cv" not in restored._validation_strategy


def test_reweighted_fairness_candidates_keep_ordinary_cv(tmp_path):
    rng = np.random.default_rng(1906)
    X = pd.DataFrame({"group_signal": np.repeat([0., 1.], 60), "noise": rng.normal(size=120)})
    y = np.array([0] * 48 + [1] * 12 + [0] * 12 + [1] * 48)
    sensitive = pd.DataFrame({"group": np.repeat(["A", "B"], 60)})
    root = tmp_path / "mitigation"
    model = AutoML(results_path=str(root), mode="Compete", algorithms=["Linear"],
                   total_time_limit=120, fairness_metric="demographic_parity_ratio",
                   fairness_threshold=0.8, train_ensemble=False, stack_models=False,
                   start_random_models=1, hill_climbing_steps=0,
                   golden_features=False, features_selection=False, feature_discovery=False,
                   mix_encoding=False, kmeans_features=False, boost_on_errors=False,
                   verbose=0, explain_level=0, n_jobs=2)
    model.fit(X, y, sensitive_features=sensitive)
    assert any("SampleWeigthing" in m.get_name() for m in model._models)
    for candidate in model._models:
        assert candidate.validation_params["k_folds"] == 8
        assert "nested_cv" not in candidate.validation_params
        assert candidate.get_validation_predictions().index.get_level_values("validation_fold").nunique() == 8
        assert len(candidate.learners) == 8
    assert not list(root.glob("*/nested-validation.json"))
