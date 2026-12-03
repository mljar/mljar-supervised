"""One isolated benchmark case. Invoked by runner, not directly by pytest."""

import argparse
import cProfile
import gc
import importlib.metadata
import json
import logging
import os
from pathlib import Path
import traceback
import warnings
import weakref

from tests.performance.instrumentation import Recorder


def write_json(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2, default=str))
    temporary.replace(path)


def dataset(case):
    """Bounded temporary memory: generate features in chunks and use 10 signal columns."""
    import numpy as np
    import pandas as pd

    rng = np.random.default_rng(case["seed"])
    rows, features = case["rows"], case["features"]
    X = np.empty((rows, features), dtype=case.get("dtype", "float64"))
    for start in range(0, rows, 4096):
        size = min(4096, rows - start)
        X[start : start + size] = rng.standard_normal((size, features))
    signal = X[:, : min(10, features)] @ rng.normal(size=min(10, features))
    signal += rng.normal(scale=0.5, size=rows)
    if case["task"] == "regression":
        y = signal
    else:
        classes = (
            case.get("classes", 10)
            if case["task"] == "multiclass_classification"
            else 2
        )
        quantiles = (
            [0.95]
            if case.get("imbalanced") and classes == 2
            else np.arange(1, classes) / classes
        )
        y = np.digitize(signal, np.quantile(signal, quantiles))
    frame = pd.DataFrame(
        X, columns=[f"feature_{i}" for i in range(features)], copy=False
    )
    if case.get("mixed"):
        for i in range(min(5, features)):
            frame[f"feature_{i}"] = rng.integers(
                0, case.get("cardinality", 20), rows
            ).astype(str)
    missing = case.get("missing", 0)
    if missing:
        for column in frame.columns:
            frame.loc[rng.random(rows) < missing, column] = np.nan
    # Total rows includes a fixed external 20% holdout, shared by every mode.
    split = int(rows * 0.8)
    return frame.iloc[:split], frame.iloc[split:], y[:split], y[split:]


def options(case, path):
    params = dict(
        results_path=str(path),
        mode=case.get("mode", "Explain"),
        ml_task=case["task"],
        n_jobs=case["jobs"],
        random_state=case["seed"],
        total_time_limit=case["automl_seconds"],
        verbose=2,
    )
    if case.get("algorithm"):
        params.update(
            algorithms=[case["algorithm"]],
            train_ensemble=False,
            stack_models=False,
            explain_level=0,
            golden_features=False,
            features_selection=False,
            start_random_models=1,
            hill_climbing_steps=0,
            boost_on_errors=False,
            kmeans_features=False,
            mix_encoding=False,
            validation_strategy={
                "validation_type": "split",
                "train_ratio": 0.8,
                "shuffle": True,
                "stratify": case["task"] != "regression",
            },
        )
    if params["mode"] == "Optuna":
        params["optuna_time_budget"] = case.get("optuna_seconds", 10)
    params.update(case.get("overrides", {}))
    return params


def check_predictions(model, X, y, task):
    import numpy as np
    from sklearn.metrics import accuracy_score, log_loss, mean_squared_error

    predicted = model.predict(X)
    assert predicted.shape == (
        len(y),
    ), f"Unexpected prediction shape: {predicted.shape}"
    if task == "regression":
        assert np.isfinite(predicted).all()
        return predicted, {"rmse": float(mean_squared_error(y, predicted) ** 0.5)}
    probabilities = model.predict_proba(X)
    assert probabilities.ndim == 2 and probabilities.shape[0] == len(y)
    assert probabilities.shape[1] == model.n_classes
    assert np.isfinite(probabilities).all()
    assert ((probabilities >= -1e-8) & (probabilities <= 1 + 1e-8)).all()
    np.testing.assert_allclose(probabilities.sum(axis=1), 1, atol=1e-5)
    labels = [
        int(str(c).removeprefix("prediction_"))
        for c in model.predict_all(X.iloc[:1]).columns
        if c != "label"
    ]
    order = np.argsort(labels)
    return probabilities, {
        "accuracy": float(accuracy_score(y, predicted)),
        "logloss": float(log_loss(y, probabilities[:, order], labels=sorted(labels))),
    }


def run(case, out):
    recorder = Recorder(out / "events.jsonl")
    result = {"status": "error"}
    profiler = cProfile.Profile() if case.get("profile") else None
    try:
        with recorder.span("imports"):
            import numpy as np
            from supervised import AutoML
            from supervised.algorithms.registry import AlgorithmsRegistry
        result["versions"] = {
            name: importlib.metadata.version(name)
            for name in (
                "numpy",
                "pandas",
                "scikit-learn",
                "threadpoolctl",
                "joblib",
                "psutil",
                "xgboost",
                "lightgbm",
                "catboost",
            )
        }
        logging.basicConfig(
            filename=str(out / "debug.log"),
            force=True,
            level=logging.DEBUG if case.get("debug", True) else logging.WARNING,
            format="%(asctime)s %(process)d %(name)s %(levelname)s %(message)s",
        )
        import supervised.utils.config as log_config

        log_config.LOG_LEVEL = (
            logging.DEBUG if case.get("debug", True) else logging.WARNING
        )
        logging.captureWarnings(True)
        warnings.simplefilter("default")
        for name, logger in logging.Logger.manager.loggerDict.items():
            if name == "supervised" or name.startswith("supervised."):
                if isinstance(logger, logging.Logger):
                    logger.setLevel(
                        logging.DEBUG if case.get("debug", True) else logging.WARNING
                    )
        for name in ("matplotlib", "numba", "PIL"):
            logging.getLogger(name).setLevel(logging.WARNING)
        algorithm = case.get("algorithm")
        if algorithm and algorithm not in AlgorithmsRegistry.registry[case["task"]]:
            result.update(
                status="unsupported", reason="Algorithm not registered for this task"
            )
            return result
        if case.get("instrument", True):
            recorder.install()
            if case.get("record_nn_threads"):
                from sklearn.neural_network import MLPClassifier, MLPRegressor

                recorder.wrap(MLPClassifier, "fit")
                recorder.wrap(MLPClassifier, "predict_proba")
                recorder.wrap(MLPRegressor, "fit")
                recorder.wrap(MLPRegressor, "predict")
        if "numpy_global_seed" in case:
            np.random.seed(case["numpy_global_seed"])
        with recorder.span("dataset"):
            X_train, X_test, y_train, y_test = dataset(case)
        result["data"] = {
            "train_rows": len(y_train),
            "holdout_rows": len(y_test),
            "feature_bytes": int(
                X_train.memory_usage(deep=True).sum()
                + X_test.memory_usage(deep=True).sum()
            ),
        }
        result["fits"] = []
        if case.get("validation_only"):
            from tests.performance.validation_probe import run as validation_probe

            result.update(validation_probe(case, out, recorder, X_train, y_train))
            return result
        observed_stores = weakref.WeakSet()
        result["thread_environment"] = {
            key: os.environ.get(key)
            for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")
        }
        if profiler:
            profiler.enable()
        for cycle in range(case.get("fit_cycles", 1)):
            dataset_seed = case["seed"]
            if case.get("regenerate_each_fit"):
                dataset_seed += cycle
                if cycle:
                    with recorder.span("dataset", cycle=cycle):
                        X_train, X_test, y_train, y_test = dataset(
                            dict(case, seed=dataset_seed)
                        )
            params = options(case, out / f"automl_{cycle}")
            model = AutoML(**params)
            try:
                with recorder.span("fit", cycle=cycle):
                    model.fit(X_train, y_train)
            finally:
                if (
                    model.tuner is not None
                    and getattr(model.tuner, "_data_store", None) is not None
                ):
                    observed_stores.add(model.tuner._data_store)
                result["last_resolved_algorithms"] = getattr(model, "_algorithms", None)
                result["last_model_statuses"] = getattr(model, "_all_params", {})
                write_json(out / "worker_result.json", result)
            fit = {
                "dataset_seed": dataset_seed,
                "requested": params,
                "resolved": {
                    k: v
                    for k, v in vars(model).items()
                    if k
                    in (
                        "_algorithms",
                        "_validation_strategy",
                        "_explain_level",
                        "_stack_models",
                        "_train_ensemble",
                        "_golden_features",
                        "_features_selection",
                        "_n_jobs",
                    )
                },
                "models": [m.get_name() for m in model._models],
                "model_statuses": [
                    {"step": step, "name": p.get("name"), "status": p.get("status")}
                    for step, entries in model._all_params.items()
                    for p in entries
                ],
            }
            result["fits"].append(fit)
            # Persist fit evidence before prediction/reload checks can fail.
            write_json(out / "worker_result.json", result)
            with recorder.span("prediction_checks", cycle=cycle):
                reference, quality = check_predictions(
                    model, X_test, y_test, case["task"]
                )
                fit["quality"] = quality
                if case.get("save_predictions"):
                    np.save(out / f"holdout_predictions_{cycle}.npy", reference)
                    np.save(out / f"holdout_targets_{cycle}.npy", y_test)
            for repeat in range(case.get("predict_repeats", 1)):
                with recorder.span("repeat_prediction", cycle=cycle, repeat=repeat):
                    candidate, _ = check_predictions(
                        model, X_test, y_test, case["task"]
                    )
                    np.testing.assert_allclose(
                        candidate, reference, rtol=1e-6, atol=1e-7
                    )
                del candidate
            with recorder.span("release_before_reload", cycle=cycle):
                del model
                gc.collect()
            with recorder.span("reload_check", cycle=cycle):
                loaded = AutoML(results_path=params["results_path"])
                candidate, _ = check_predictions(loaded, X_test, y_test, case["task"])
                np.testing.assert_allclose(candidate, reference, rtol=1e-6, atol=1e-7)
            with recorder.span("cleanup", cycle=cycle):
                del loaded, candidate, reference
                gc.collect()
                from supervised.utils.utils import Store

                if hasattr(Store, "data"):
                    # Allows paired runs against the pre-ownership revision.
                    fit["retained_store_entries"] = len(Store.data)
                    fit["store_logical_bytes"] = sum(
                        int(value.memory_usage(deep=False).sum())
                        for value in Store.data.values()
                    )
                else:
                    fit["retained_store_entries"] = sum(
                        len(store) for store in observed_stores
                    )
                    fit["store_logical_bytes"] = sum(
                        store.logical_bytes() for store in observed_stores
                    )
        statuses = [p["status"] for f in result["fits"] for p in f["model_statuses"]]
        result["status"] = (
            "partial" if any(s != "trained" for s in statuses) else "success"
        )
        if any(out.glob("automl_*/errors.md")):
            result["status"] = "partial"
    except BaseException as exc:
        excluded = (
            case.get("algorithm") and result.get("last_resolved_algorithms") == []
        )
        result.update(
            status="excluded" if excluded else "error",
            exception=type(exc).__name__,
            message=str(exc),
            traceback=traceback.format_exc(),
        )
        traceback.print_exc()
    finally:
        if profiler:
            profiler.disable()
            profiler.dump_stats(str(out / "profile.pstats"))
        if os.name == "posix":
            import resource

            high_water = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            result["worker_high_water_rss_bytes"] = high_water * (
                1 if __import__("sys").platform == "darwin" else 1024
            )
        recorder.close()
        write_json(out / "worker_result.json", result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("case", type=Path)
    args = parser.parse_args()
    case = json.loads(args.case.read_text())
    run(case, args.case.parent)
