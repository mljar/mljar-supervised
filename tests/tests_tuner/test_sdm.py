import copy
import warnings
from types import SimpleNamespace
from unittest.mock import patch

import pandas as pd
import pytest

from supervised.algorithms.registry import AlgorithmsRegistry
from supervised.tuner.mljar_tuner import MljarTuner


@pytest.mark.parametrize("task", ["binary_classification", "regression"])
def test_tfms_supply_stacking_features_but_never_train_on_them(task):
    from supervised import AutoML
    from supervised.tuner.stacking import select_stacking_models

    kinds = ["Kumo", "TabICLv2", "RealMLP", "TabM", "Xgboost"]
    t = tuner(algorithms=kinds, ml_task=task,
              eval_metric="rmse" if task == "regression" else "auc",
              validation_strategy={"validation_type": "kfold", "k_folds": 5,
                                   "X_path": "/run/X.data"})
    models = []
    for kind in kinds:
        params = t._get_model_params(kind, seed=1)
        params.update(name=kind, data_type="original")
        models.append(SimpleNamespace(
            params=params, _is_stacked=False,
            get_name=lambda kind=kind: kind, get_type=lambda kind=kind: kind,
            get_final_loss=lambda: 0.1, is_valid=lambda: True, is_fair=lambda: True,
            get_out_of_folds=lambda: pd.DataFrame({"prediction": [0.2, 0.8]}),
        ))
    inputs = select_stacking_models(models)
    assert {m.get_type() for m in inputs} == set(kinds)
    automl = AutoML()
    automl._ml_task, automl._stacked_models = task, inputs
    stacked = automl.get_stacked_data(pd.DataFrame({"original": [1., 2.]}))
    assert {"Kumo_prediction", "TabICLv2_prediction"}.issubset(stacked.columns)
    generated = t.get_params_stack_models(inputs)
    assert {p["learner"]["model_type"] for p in generated} == {"RealMLP", "TabM", "Xgboost"}
    assert all(p["is_stacked"] and p["validation_strategy"]["X_path"] == "/run/X_stacked.data"
               for p in generated)
    assert all(m.params["validation_strategy"]["X_path"] == "/run/X.data" for m in inputs)


def tuner(**kwargs):
    params = dict(
        tuner_params={
            "start_random_models": 3,
            "hill_climbing_steps": 1,
            "top_models_to_improve": 1,
        },
        algorithms=["Kumo"],
        ml_task="binary_classification",
        eval_metric="auc",
        validation_strategy={},
        explain_level=1,
        data_info={"columns_info": {}, "target_info": [], "rows": 100, "cols": 5},
        golden_features=False,
        features_selection=False,
        train_ensemble=False,
        stack_models=False,
        adjust_validation=False,
        boost_on_errors=False,
        kmeans_features=False,
        mix_encoding=False,
        optuna_time_budget=None,
        optuna_init_params={},
        optuna_verbose=False,
        n_jobs=2,
        seed=42,
    )
    params.update(kwargs)
    return MljarTuner(**params)


def test_default_and_random_scheduling():
    t = tuner(custom_params={"kumo": {"device": "cpu", "predict_batch_size": 64}})
    before = copy.deepcopy(
        AlgorithmsRegistry.registry["binary_classification"]["Kumo"]["default_params"]
    )
    default = t.default_params(0)
    assert len(default) == 1
    assert default[0]["learner"]["predict_batch_size"] == 64
    assert default[0]["learner"]["eval_metric_name"] == "auc"
    assert default[0]["learner"]["num_estimators"] == 16
    random = t.get_not_so_random_params(1, [])
    assert len(random) == 2
    assert all(p["learner"]["predict_batch_size"] == 64 for p in random)
    assert (
        AlgorithmsRegistry.registry["binary_classification"]["Kumo"]["default_params"]
        == before
    )
    assert "scale" not in str(default[0]["preprocessing"])


@pytest.mark.parametrize("task,metric", [
    ("binary_classification", "auc"),
    ("multiclass_classification", "logloss"),
    ("regression", "rmse"),
])
@pytest.mark.parametrize("tfms", [["Kumo", "TabICLv2"], ["TabICLv2"], []])
def test_foundation_models_run_first_in_default_and_each_tuning_round(task, metric, tfms):
    defaults = ["LightGBM", "Xgboost", "Neural Network", "RealMLP",
                "TabM", "CatBoost", "Random Forest", "Extra Trees", "Nearest Neighbors"]
    tuning = ["LightGBM", "Xgboost", "Random Forest", "Extra Trees",
              "Neural Network", "RealMLP", "TabM", "CatBoost", "Nearest Neighbors"]
    # Input order does not control scheduling, and disabled TFMs must stay absent.
    t = tuner(algorithms=defaults + tfms, ml_task=task, eval_metric=metric)
    default_params = t.default_params(4)
    assert [p["learner"]["model_type"] for p in default_params] == tfms + defaults
    candidates = t.get_not_so_random_params(4 + len(default_params), [])
    order = [p["learner"]["model_type"] for p in candidates]
    tuning_tfms = ["Kumo"] if "Kumo" in tfms else []
    round_order = tuning_tfms + tuning
    assert order[:len(round_order)] == round_order
    assert order[len(round_order):2 * len(round_order)] == round_order
    assert order.count("Kumo") == (2 if "Kumo" in tfms else 0)
    assert order.count("TabICLv2") == 0


@pytest.mark.parametrize("algorithm", ["Kumo", "TabICLv2"])
def test_weighted_candidates_are_skipped_silently_and_recorded(algorithm):
    t = tuner(algorithms=[algorithm], data_info={"is_sample_weighted": True})
    with warnings.catch_warnings(record=True) as captured:
        warnings.simplefilter("always")
        assert t._get_model_params(algorithm, 1) is None
        assert t._get_model_params(algorithm, 2) is None
    assert not captured
    assert t._weight_skip_reported == {algorithm}


@pytest.mark.parametrize("algorithm", ["Kumo", "TabICLv2"])
def test_boost_on_errors_silently_excludes_sdm(algorithm):
    t = tuner(algorithms=[algorithm])
    with patch.object(
        t,
        "df_models_algorithms",
        return_value=(pd.DataFrame({"model_type": [algorithm]}), [algorithm]),
    ), warnings.catch_warnings(record=True) as captured:
        warnings.simplefilter("always")
        assert t.boost_params([], "/unused", 60) == []
    assert not captured
    assert t._weight_skip_reported == {algorithm}


@pytest.mark.parametrize(
    "method",
    [
        "fairness_optimization_binary_classification",
        "fairness_optimization_multiclass_classification",
        "fairness_optimization_regression",
    ],
)
def test_fairness_never_reweights_kumo(method):
    # Exclude before fairness weights/model-specific methods are consulted.
    from types import SimpleNamespace

    t = tuner()
    m = SimpleNamespace(params={"preprocessing": {}})
    data = pd.DataFrame({"model_type": ["Kumo"], "model": [m]})
    with patch.object(t, "df_models_algorithms", return_value=(data, ["Kumo"])), patch(
        "supervised.tuner.mljar_tuner.load_data",
        side_effect=[pd.DataFrame({"group": [0, 1]}), pd.DataFrame({"target": [0, 1]})],
    ):
        with warnings.catch_warnings(record=True) as captured:
            warnings.simplefilter("always")
            assert getattr(t, method)([], "/unused") == []
        assert not captured


def test_tabiclv2_scheduling_and_weights():
    t = tuner(
        algorithms=["TabICLv2"], custom_params={"tabiclv2": {"predict_batch_size": 128}}
    )
    params = t.default_params(0)
    assert len(params) == 1
    assert params[0]["learner"]["model_type"] == "TabICLv2"
    assert params[0]["learner"]["predict_batch_size"] == 128
    assert len(t.get_not_so_random_params(1, [])) == 0
    t = tuner(algorithms=["TabICLv2"], data_info={"is_sample_weighted": True})
    with warnings.catch_warnings(record=True) as captured:
        warnings.simplefilter("always")
        assert t._get_model_params("TabICLv2", 1) is None
    assert not captured


def test_kumo_sizes_search_and_fixed_override():
    info = AlgorithmsRegistry.registry["binary_classification"]["Kumo"]
    assert info["params"]["size"] == ["small", "medium", "large"]
    assert info["params"]["num_estimators"] == [8, 16]
    assert AlgorithmsRegistry.registry["binary_classification"]["TabICLv2"]["params"]["num_estimators"] == [8]
    assert info["default_params"]["size"] == "large"
    t = tuner(custom_params={"kumo": {"size": "small", "num_estimators": 4}})
    assert t.default_params(0)[0]["learner"]["size"] == "small"
    assert all(
        p["learner"]["size"] == "small" for p in t.get_not_so_random_params(1, [])
    )

    assert t.default_params(0)[0]["learner"]["num_estimators"] == 4


@pytest.mark.parametrize("algorithm", ["Kumo", "TabICLv2"])
@pytest.mark.parametrize("precision", [None, "fp16", "fp32"])
def test_initial_precision_and_fixed_overrides(algorithm, precision):
    custom = {algorithm: {"precision": precision}} if precision else {}
    t = tuner(algorithms=[algorithm], custom_params=custom)
    assert t.default_params(0)[0]["learner"]["precision"] == (precision or "fp16")
    for seed in range(5):
        assert t._get_model_params(algorithm, seed)["learner"]["precision"] == (
            precision or "fp16"
        )


@pytest.mark.parametrize("algorithm", ["Kumo", "TabICLv2"])
@pytest.mark.parametrize("precision", [None, "fp16", "fp32"])
@pytest.mark.parametrize("available", [True, False])
def test_precision_hill_climbing_admission_and_deduplication(
    algorithm, precision, available
):
    from types import SimpleNamespace
    from unittest.mock import Mock

    custom = {algorithm: {"precision": precision}} if precision else {}
    t = tuner(algorithms=[algorithm], custom_params=custom)
    params = t.default_params(0)[0]
    original = copy.deepcopy(params)
    fold = SimpleNamespace(can_try_fp32=Mock(return_value=available))
    model = SimpleNamespace(params=params, get_name=lambda: "1_Model", learners=[fold])
    frame = pd.DataFrame({"model_type": [algorithm], "model": [model]})
    t._unique_params_keys.append(t.get_params_key(params))
    # Generic hill climbing may also propose FP32; schedule only one copy.
    proposal = dict(params["learner"], precision="fp32")
    with patch.object(
        t, "df_models_algorithms", return_value=(frame, [algorithm])
    ), patch("supervised.tuner.mljar_tuner.HillClimbing.get", return_value=[proposal]):
        candidates = t.get_hill_climbing_params([model])
        assert candidates == []
    assert params == original


def test_precision_trial_checks_every_fold_and_skips_missing_metadata():
    from types import SimpleNamespace
    from unittest.mock import Mock

    t = tuner()
    params = t.default_params(0)[0]
    model = SimpleNamespace(params=params, get_name=lambda: "1_Kumo")
    frame = pd.DataFrame({"model_type": ["Kumo"], "model": [model]})
    with patch.object(t, "df_models_algorithms", return_value=(frame, ["Kumo"])), patch(
        "supervised.tuner.mljar_tuner.HillClimbing.get",
        side_effect=lambda *a: [None, None],
    ):
        assert t.get_hill_climbing_params([model]) == []
        model.learners = [
            SimpleNamespace(can_try_fp32=Mock(return_value=True)),
            SimpleNamespace(can_try_fp32=Mock(return_value=False)),
        ]
        assert t.get_hill_climbing_params([model]) == []
        for fold in model.learners:
            fold.can_try_fp32.assert_not_called()


@pytest.mark.parametrize("algorithm", ["Kumo", "TabICLv2"])
def test_context_size_is_not_searched(algorithm):
    registry = AlgorithmsRegistry.registry["binary_classification"][algorithm]
    assert "max_context_size" not in registry["default_params"]
    t = tuner(algorithms=[algorithm])
    candidates = t.default_params(0) + t.get_not_so_random_params(1, [])
    assert candidates
    assert all("max_context_size" not in p["learner"] for p in candidates)
