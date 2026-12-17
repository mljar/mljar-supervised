import copy
import gc
import json
import logging
import os
import time
import uuid
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd

from supervised.algorithms.factory import AlgorithmFactory
from supervised.algorithms.registry import (
    BINARY_CLASSIFICATION,
    MULTICLASS_CLASSIFICATION,
    REGRESSION,
    AlgorithmsRegistry,
)
from supervised.callbacks.callback_list import CallbackList
from supervised.exceptions import AutoMLException, BudgetExceededError
from supervised.prediction import current_prediction_context, prediction_scope
from supervised.preprocessing.preprocessing import Preprocessing
from supervised.utils.additional_metrics import AdditionalMetrics
from supervised.utils.artifact_paths import portable_artifact_path, resolve_artifact_path
from supervised.utils.config import LOG_LEVEL
from supervised.utils.jsonencoder import MLJSONEncoder
from supervised.utils.metric import FBETA_METRICS, Metric
from supervised.validation.validation_step import ValidationStep

logger = logging.getLogger(__name__)
logger.setLevel(LOG_LEVEL)

import joblib

from supervised.tuner.optuna.tuner import OptunaTuner
from supervised.utils.learning_curves import LearningCurves


class ModelFramework:

    def __init__(self, params, callbacks=[], data_store=None, training_budget=None):
        self.training_budget = training_budget
        logger.debug("ModelFramework.__init__")
        self._data_store = data_store
        self.uid = str(uuid.uuid4())

        for i in ["learner", "validation_strategy"]:  # mandatory parameters
            if i not in params:
                msg = "Missing {0} parameter in ModelFramework params".format(i)
                logger.error(msg)
                raise ValueError(msg)

        self.params = params
        self.callbacks = CallbackList(callbacks)

        self._name = params.get("name", "model")
        self.additional_params = params.get("additional")
        self.preprocessing_params = params.get("preprocessing")
        self.validation_params = params.get("validation_strategy")
        self.learner_params = params.get("learner")
        self._neural_seed_count = params.get("neural_seed_count", 1)
        if type(self._neural_seed_count) is not int or self._neural_seed_count < 1:
            raise ValueError("neural_seed_count must be a positive integer")
        if self._neural_seed_count > 1 and self.learner_params.get("model_type") not in ("RealMLP", "TabM"):
            raise ValueError("Multiple training seeds are supported only for RealMLP and TabM")

        self._ml_task = params.get("ml_task")
        self._explain_level = params.get("explain_level")
        self._is_stacked = params.get("is_stacked", False)

        self.validation = None
        self.preprocessings = []
        self.learners = []
        self._validation_models = None
        self._tfm_full_context = None

        self.train_time = None
        self.final_loss = None
        self.metric_name = None
        self.oof_predictions = None
        self._additional_metrics = None
        self._threshold = None  # used only for binary classifiers
        self._max_time_for_learner = params.get("max_time_for_learner", 3600)
        self._oof_predictions_fname = None
        self._validation_predictions_fname = None
        self._single_prediction_time = None  # prediction time on single sample
        self._optuna_time_budget = params.get("optuna_time_budget")
        self._optuna_init_params = params.get("optuna_init_params", {})
        self._optuna_verbose = params.get("optuna_verbose", True)

        self._fairness_metric = params.get("fairness_metric")
        self._fairness_threshold = params.get("fairness_threshold")
        self._privileged_groups = params.get("privileged_groups", [])
        self._underprivileged_groups = params.get("underprivileged_groups", [])
        self._fairness_optimization = params.get("fairness_optimization")
        self._is_fair = None

        # the automl random state from AutoML constructor, used in Optuna optimizer
        self._automl_random_state = params.get("automl_random_state", 42)

    def get_train_time(self):
        return self.train_time

    def predictions(
        self,
        learner,
        preproces,
        X_train,
        y_train,
        sample_weight,
        sensitive_features,
        X_validation,
        y_validation,
        sample_weight_validation,
        sensitive_features_validation,
    ):
        y_train_true = y_train
        y_validation_true = y_validation
        if learner.algorithm_short_name in ["Kumo", "TabICLv2"]:
            y_train_predicted, y_validation_predicted = learner.training_predictions(X_train, X_validation)
        else:
            y_train_predicted = learner.predict(X_train)
            y_validation_predicted = learner.predict(X_validation)

        y_train_true = preproces.inverse_scale_target(y_train_true)
        y_train_predicted = preproces.inverse_scale_target(y_train_predicted)
        y_validation_true = preproces.inverse_scale_target(y_validation_true)
        y_validation_predicted = preproces.inverse_scale_target(y_validation_predicted)

        y_validation_columns = []
        if self._ml_task == MULTICLASS_CLASSIFICATION:
            # y_train_true = preproces.inverse_categorical_target(y_train_true)
            # y_validation_true = preproces.inverse_categorical_target(y_validation_true)
            # get columns, omit the last one (it is label)
            y_validation_columns = preproces.prepare_target_labels(
                y_validation_predicted
            ).columns.tolist()[:-1]
        elif self._ml_task == BINARY_CLASSIFICATION:
            class_names = self.preprocessings[-1].get_target_class_names()
            y_validation_columns = "prediction"
            if not ("0" in class_names and "1" in class_names):
                y_validation_columns = (
                    f"prediction_0_for_{class_names[0]}_1_for_{class_names[1]}"
                )
        else:
            y_validation_columns = "prediction"

        return {
            "y_train_true": y_train_true,
            "y_train_predicted": y_train_predicted,
            "sample_weight": sample_weight,
            "sensitive_features": sensitive_features,
            "y_validation_true": y_validation_true,
            "y_validation_predicted": y_validation_predicted,
            "sample_weight_validation": sample_weight_validation,
            "sensitive_features_validation": sensitive_features_validation,
            "validation_index": X_validation.index,
            "validation_columns": y_validation_columns,
        }

    def train(self, results_path, model_subpath):
        self._shared_selection = None
        early = self.callbacks.get("early_stopping")
        keep_best = early.keep_best_model if early is not None else None
        try:
            if self.validation_params.get("nested_cv"):
                from supervised.nested_validation import train_nested
                return train_nested(self, results_path, model_subpath)
            return self._train(results_path, model_subpath)
        except BaseException as exc:
            if self.training_budget is not None:
                self.training_budget.status = "not_trained"
                self.training_budget.reason = f"{type(exc).__name__}: {exc}"
            raise
        finally:
            if self.training_budget is not None and hasattr(self, "_expected_folds"):
                report = self.training_budget.report(self._expected_folds)
                self.params["training_completion"] = report
                path = Path(results_path) / model_subpath / "training_completion.json"
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(json.dumps(report, indent=2))
            if self._shared_selection is not None:
                self._shared_selection.close()
                self._shared_selection = None
            if early is not None:
                early.keep_best_model = keep_best

    def _train(self, results_path, model_subpath):
        from supervised.utils.native_compatibility import require_algorithm

        require_algorithm(self.learner_params.get("model_type"), "model training")
        logger.debug(f"ModelFramework.train {self.learner_params.get('model_type')}")

        start_time = time.time()
        budget_started = time.monotonic()
        candidate_limit = self.params.get("candidate_time_limit")
        completed_folds = 0
        np.random.seed(self.learner_params["seed"])

        optuna_tuner = None
        if self._optuna_time_budget is not None and OptunaTuner.is_optimizable(
            self.learner_params.get("model_type", "")
        ):
            optuna_tuner = OptunaTuner(
                results_path,
                ml_task=self._ml_task,
                eval_metric=self.get_metric(),
                time_budget=self._optuna_time_budget,
                init_params=self._optuna_init_params,
                verbose=self._optuna_verbose,
                n_jobs=self.learner_params.get("n_jobs", -1),
                random_state=self._automl_random_state,
            )

        self.validation = ValidationStep(
            self.validation_params, data_store=self._data_store
        )

        repeats = self.validation.get_repeats()
        folds_per_seed = repeats * self.validation.get_n_splits()
        expected_folds = folds_per_seed * self._neural_seed_count
        self._expected_folds = expected_folds
        early = self.callbacks.get("early_stopping")
        if early is not None:
            early.seed_count = self._neural_seed_count
        if self.training_budget is None:
            from supervised.tuner.fold_budget import FoldBudget
            total = self.callbacks.get("total_time_constraint")
            available = candidate_limit
            finishing = available
            if total is not None and total.total_time_limit is not None:
                available = total.total_time_limit - (time.time() - total.total_time_start)
                finishing = available + 0.1 * total.total_time_limit
            self.training_budget = FoldBudget(available, finishing, candidate_limit)
        self.training_budget.status = "not_trained"
        full_context = None
        if (self.get_type() in ("Kumo", "TabICLv2") and expected_folds > 1
                and not self.params.get("nested_inner")):
            from supervised.tfm_full_context import TFMFullContext

            full_context = TFMFullContext(self, results_path, model_subpath, budget_started)
        from supervised.algorithms.shared_boosting import SUPPORTED
        from supervised.shared_boosting import SharedBoostingSelection

        if (self.get_type() in SUPPORTED and (expected_folds > 1 or self.params.get("nested_inner"))
                and self.callbacks.get("early_stopping") is not None):
            self._shared_selection = SharedBoostingSelection(
                resolve_artifact_path(results_path, model_subpath), self.get_metric(),
            )
            self._shared_selection.ignore_sample_weight = self.params.get("injected_sample_weight", False)
            # Full boosters are already saved per fold; do not duplicate them in RAM.
            self.callbacks.get("early_stopping").keep_best_model = False
        elif (self.get_type() == "RealMLP" and (expected_folds > 1 or self.params.get("nested_inner"))
              and self.learner_params.get("shared_checkpoint_selection", True)
              and self.callbacks.get("early_stopping") is not None):
            from supervised.shared_realmlp import SharedRealMLPSelection

            self._shared_selection = SharedRealMLPSelection(
                resolve_artifact_path(results_path, model_subpath), self.get_metric(),
                self.learner_params.get("checkpoint_interval", 10),
            )
            self.callbacks.get("early_stopping").keep_best_model = False
        elif (self.get_type() == "TabM" and (expected_folds > 1 or self.params.get("nested_inner"))
              and self.learner_params.get("shared_checkpoint_selection", True)
              and self.callbacks.get("early_stopping") is not None):
            from supervised.shared_tabm import SharedTabMSelection

            self._shared_selection = SharedTabMSelection(
                resolve_artifact_path(results_path, model_subpath), self.get_metric(),
                self.learner_params.get("checkpoint_interval", 1),
            )
            self.callbacks.get("early_stopping").keep_best_model = False
        base_seed = self.learner_params["seed"]
        for seed_repeat in range(repeats * self._neural_seed_count):
            seed_index, repeat = divmod(seed_repeat, repeats)
            repeat_seed = int(base_seed) + seed_index * repeats + repeat
            for k_fold in range(self.validation.get_n_splits()):
                self.training_budget.check(expected_folds)
                fold_started = time.monotonic()
                train_data, validation_data = self.validation.get_split(k_fold, repeat)
                logger.debug(
                    "Data split, train X:{} y:{}, validation X:{}, y:{}".format(
                        train_data["X"].shape,
                        train_data["y"].shape,
                        validation_data["X"].shape,
                        validation_data["y"].shape,
                    )
                )
                if "sample_weight" in train_data:
                    logger.debug("Sample weight available during the training.")

                np.random.seed(repeat_seed)
                preprocessing_params = copy.deepcopy(self.preprocessing_params)
                preprocessing_params["training_seed"] = repeat_seed
                # the proprocessing is done at every validation step
                self.preprocessings += [
                    Preprocessing(
                        preprocessing_params, self.get_name(), k_fold, repeat,
                        results_path=results_path,
                    )
                ]

                X_train, y_train, sample_weight = self.preprocessings[
                    -1
                ].fit_and_transform(
                    train_data["X"], train_data["y"], train_data.get("sample_weight")
                )
                (
                    X_validation,
                    y_validation,
                    sample_weight_validation,
                ) = self.preprocessings[-1].transform(
                    validation_data["X"],
                    validation_data["y"],
                    validation_data.get("sample_weight"),
                )
                self._budget_dimensions = dict(
                    train_rows=len(X_train), validation_rows=len(X_validation),
                    features=X_train.shape[1],
                )

                # skip preprocessing for sensitive features
                # TODO: need to add sensitive features in preprocessing because some rows might be skipped (missing target)
                # then we need to skip some rows in sensitive features as well
                # TODO: drop rows if there is missing data in sensitive feature?

                # get sensitive features from data split
                sensitive_features = train_data.get("sensitive_features")
                sensitive_features_validation = validation_data.get(
                    "sensitive_features"
                )

                if optuna_tuner is not None:
                    optuna_start_time = time.time()
                    self.learner_params = optuna_tuner.optimize(
                        self.learner_params.get("model_type", ""),
                        self.params.get("data_type", ""),
                        X_train,
                        y_train,
                        sample_weight,
                        X_validation,
                        y_validation,
                        sample_weight_validation,
                        self.learner_params,
                    )
                    # exclude optuna optimize time from model training
                    start_time += time.time() - optuna_start_time

                self.learner_params.update(self.params.get("custom_params", {}))
                self.learner_params["explain_level"] = self._explain_level
                learner_params = copy.deepcopy(self.learner_params)
                learner_params["seed"] = repeat_seed
                learner_params["repeat_seed_policy"] = "base_plus_repeat"
                learner_params["base_training_seed"] = int(base_seed)
                learner_params["cv_repeat"] = repeat
                learner_params["cv_fold"] = k_fold
                self.learners += [
                    AlgorithmFactory.get_algorithm(learner_params)
                ]
                learner = self.learners[-1]
                learner.set_learner_name(k_fold, repeat, repeats)
                if self._neural_seed_count > 1:
                    learner.name += f"_seed_{base_seed + seed_index}"

                self.callbacks.add_and_set_learner(learner)
                self.callbacks.on_learner_train_start()

                log_to_file = os.path.join(
                    results_path, model_subpath, f"{learner.name}_training.log"
                )

                for i in range(learner.max_iters):
                    self.callbacks.on_iteration_start()

                    fit = learner.fit
                    if self._shared_selection is not None:
                        fit = partial(self._shared_selection.fit, learner, self.preprocessings[-1])
                    fit(
                        X_train,
                        y_train,
                        sample_weight,
                        X_validation,
                        y_validation,
                        sample_weight_validation,
                        log_to_file,
                        None,  # Once admitted, finish the fold's intended training schedule.
                    )
                    reason = getattr(learner, "training_info", {}).get("stop_reason")
                    if reason == "time_limit":
                        raise BudgetExceededError(
                            "Learner was interrupted; its checkpoint is not an eligible model.",
                            phase="fit", learner=learner.name, stop_reason=reason,
                            completed_folds=completed_folds, expected_folds=expected_folds,
                        )

                    if self.params.get("injected_sample_weight", False):
                        # print("Dont use sample weight in model evaluation")
                        sample_weight = None
                        sample_weight_validation = None

                    self.callbacks.on_iteration_end(
                        {"iter_cnt": i},
                        self.predictions(
                            learner,
                            self.preprocessings[-1],
                            X_train,
                            y_train,
                            sample_weight,
                            sensitive_features,
                            X_validation,
                            y_validation,
                            sample_weight_validation,
                            sensitive_features_validation,
                        ),
                    )

                    if learner.stop_training:
                        break
                    learner.update({"step": i})

                # end of learner iters loop
                completed_folds += 1
                try:
                    self.callbacks.on_learner_train_end()
                except BudgetExceededError as exc:
                    elapsed = time.monotonic() - budget_started
                    exc.details.update(
                        phase="between_folds", completed_folds=completed_folds,
                        expected_folds=expected_folds, elapsed=elapsed,
                        estimated_total=elapsed * expected_folds / completed_folds,
                        dimensions=self._budget_dimensions,
                    )
                    raise

                model_path = resolve_artifact_path(results_path, model_subpath)
                if self._shared_selection is None:
                    learner.interpret(
                        X_train,
                        y_train,
                        X_validation,
                        y_validation,
                        model_file_path=model_path,
                        learner_name=learner.name,
                        class_names=self.preprocessings[-1].get_target_class_names(),
                        metric_name=self.get_metric_name(),
                        ml_task=self._ml_task,
                        explain_level=self._explain_level,
                    )

                # save learner and free the memory
                p = os.path.join(model_path, learner.get_fname())
                if learner.algorithm_short_name in ["Kumo", "TabICLv2"]:
                    learner.save(p, weights_root=getattr(self, '_weights_root', results_path))
                    learner.unload()
                else:
                    learner.save(p)
                del learner.model
                learner.model = None
                # end of learner training

                # clear data
                del X_train
                del y_train
                del X_validation
                del y_validation

                if sample_weight is not None:
                    del sample_weight
                    del train_data["sample_weight"]
                if sample_weight_validation is not None:
                    del sample_weight_validation
                    del validation_data["sample_weight"]

                del train_data["X"]
                del train_data["y"]
                del validation_data["X"]
                del validation_data["y"]
                del train_data
                del validation_data

                gc.collect()
                reason = (self._shared_selection.folds[-1]["stop_reason"]
                          if self._shared_selection is not None else
                          getattr(learner, "training_info", {}).get("stop_reason", "completed_fit"))
                self.training_budget.record(learner.name, time.monotonic() - fold_started, reason)

        # end of validation loop
        if self._shared_selection is not None:
            self._shared_selection.finalize(self)
            if self._explain_level and self._explain_level > 0:
                self._interpret_shared_selection(results_path, model_subpath)
        self.callbacks.on_framework_train_end()
        # self.get_additional_metrics()
        self._additional_metrics = self.get_additional_metrics()

        if full_context is not None:
            full_context.activate()

        self.train_time = time.time() - start_time
        self.training_budget.status = "trained"
        logger.debug("ModelFramework end of training")

    def _interpret_shared_selection(self, results_path, model_subpath):
        # Reuse saved preprocessing, never refit it during finalization.
        for index, learner in enumerate(self.learners):
            self._shared_selection.check_budget()
            repeat, fold = divmod(index % (self.validation.get_repeats() * self.validation.get_n_splits()), self.validation.get_n_splits())
            train, valid = self.validation.get_split(fold, repeat)
            prep = self.preprocessings[index]
            X_train, y_train, _ = prep.transform(train["X"], train["y"], train.get("sample_weight"))
            X_valid, y_valid, _ = prep.transform(valid["X"], valid["y"], valid.get("sample_weight"))
            try:
                learner.interpret(
                    X_train, y_train, X_valid, y_valid,
                    model_file_path=resolve_artifact_path(results_path, model_subpath),
                    learner_name=learner.name, class_names=prep.get_target_class_names(),
                    metric_name=self.get_metric_name(), ml_task=self._ml_task,
                    explain_level=self._explain_level,
                )
            finally:
                learner.unload()
            del train, valid, X_train, y_train, X_valid, y_valid

    def release_learners(self):
        for learner in self.learners:
            learner.unload()

    def get_metric_name(self):
        if self.metric_name is not None:
            return self.metric_name
        early_stopping = self.callbacks.get("early_stopping")
        if early_stopping is None:
            return None
        self.metric_name = early_stopping.metric.name
        return early_stopping.metric.name

    def get_metric(self):
        early_stopping = self.callbacks.get("early_stopping")
        if early_stopping:
            return early_stopping.metric
        return Metric({"name": self.get_metric_name()})

    def get_validation_predictions(self):
        """Unaveraged fold predictions used for selection, including after reload."""
        early = self.callbacks.get("early_stopping")
        if early is not None and early.validation_predictions is not None:
            frame = early.validation_predictions.copy(deep=True)
            # Neural-network targets may be one-hot encoded; ensemble members
            # must share the same scalar class labels, just as in get_out_of_folds.
            target_cols = [c for c in frame if "target" in c]
            if len(target_cols) > 1:
                target = np.argmax(frame[target_cols].to_numpy(), axis=1)
                frame.drop(columns=target_cols, inplace=True)
                frame.insert(0, "target", target)
            return frame
        if self._validation_predictions_fname is not None:
            return pd.read_csv(
                self._validation_predictions_fname, index_col=[0, 1],
                float_precision="round_trip",
            )
        return None  # Legacy artifacts did not retain the individual repeats.

    def get_out_of_folds(self):
        if self.oof_predictions is not None:
            return self.oof_predictions.copy(deep=True)

        if self._oof_predictions_fname is not None:
            self.oof_predictions = pd.read_csv(self._oof_predictions_fname)
            return self.oof_predictions.copy(deep=True)

        early_stopping = self.callbacks.get("early_stopping")
        if early_stopping is None:
            return None
        self.oof_predictions = early_stopping.best_y_oof

        ###############################################################
        # in case of one-hot coded multiclass target
        target_cols = [
            c for c in self.oof_predictions.columns.tolist() if "target" in c
        ]
        if len(target_cols) > 1:
            target = self.oof_predictions[target_cols[0]].copy()
            target.name = "target"
            for i, t in enumerate(target_cols):
                target[self.oof_predictions[t] == 1] = i
            self.oof_predictions.drop(target_cols, axis=1, inplace=True)

            self.oof_predictions.insert(0, "target", np.array(target))

        return early_stopping.best_y_oof

    def get_final_loss(self):
        if self.final_loss is not None:
            return self.final_loss
        early_stopping = self.callbacks.get("early_stopping")
        if early_stopping is None:
            return None
        self.final_loss = early_stopping.final_loss
        return early_stopping.final_loss

    def get_selection_loss(self):
        """Compare final predictors on outer OOF, while tuning uses inner loss."""
        return self.params.get("nested_validation", {}).get("outer_mean_loss", self.get_final_loss())

    """
    def get_metric_logs(self):
        metric_logger = self.callbacks.get("metric_logger")
        if metric_logger is None:
            return None
        return metric_logger.loss_values
    """

    def get_type(self):
        return self.learner_params.get("model_type")

    def get_name(self):
        return self._name

    def involved_model_names(self):
        """Returns the list of all models involved in the current model.
        For single model, it returns the list with the name of the model.
        For ensemble model, it returns the list with the name of the ensemble and all internal models
        (used to build ensemble).
        For single model but trained on stacked data, it returns the list with the name of the model
        (names of models used in stacking are not included)."""
        return [self._name]

    def is_valid(self):
        """is_valid is used in Ensemble to check if it has more than 1 model in it.
        If Ensemble has only 1 model in it, then Ensemble shouldn't be used as best model
        """
        return True

    def is_fast_enough(self, max_single_prediction_time):
        # dont need to check
        if max_single_prediction_time is None:
            return True

        # no iformation about prediction time
        if self._single_prediction_time is None:
            return True

        return self._single_prediction_time < max_single_prediction_time

    @prediction_scope
    def predict(self, X):
        from supervised.utils.native_compatibility import require_algorithm

        require_algorithm(self.get_type(), "model prediction")
        logger.debug("ModelFramework.predict")

        if self.get_type() not in ["Kumo", "TabICLv2"]:
            current_prediction_context().release_network()

        if self.learners is None or len(self.learners) == 0:
            raise Exception("Learnes are not initialized")
        # run predict on all learners and return the average
        y_predicted = None  # np.zeros((X.shape[0],))
        for ind, learner in enumerate(self.learners):
            try:
                X_data, _, _ = self.preprocessings[ind].transform(X.copy(), None)
                y_p = learner.predict(X_data)
                y_p = self.preprocessings[ind].inverse_scale_target(y_p)
            finally:
                # Fold predictions are CPU arrays. Keep only one saved learner
                # resident, including when preprocessing/loading/prediction fails.
                # An unsaved learner has no recovery path and must stay loaded.
                if learner.model_file_path is not None:
                    learner.unload()

            y_predicted = y_p if y_predicted is None else y_predicted + y_p

        y_predicted_average = y_predicted / float(len(self.learners))

        y_predicted_final = self.preprocessings[0].prepare_target_labels(
            y_predicted_average
        )

        return y_predicted_final

    def get_additional_metrics(self):
        if self._additional_metrics is None:
            logger.debug("Compute additional metrics")
            # 'target' - the target after processing used for model training
            # 'prediction' - out of folds predictions of the model
            oof_predictions = self.get_out_of_folds()
            prediction_cols = [c for c in oof_predictions.columns if "prediction" in c]
            target_cols = [c for c in oof_predictions.columns if "target" in c]

            target = oof_predictions[target_cols]

            oof_preds = None
            if self._ml_task == MULTICLASS_CLASSIFICATION:
                oof_preds = self.preprocessings[0].prepare_target_labels(
                    oof_predictions[prediction_cols].values
                )
            else:
                oof_preds = oof_predictions[prediction_cols]

            sample_weight = None
            if "sample_weight" in oof_predictions.columns:
                sample_weight = oof_predictions["sample_weight"]

            sensitive_features = None
            sensitive_cols = [c for c in oof_predictions.columns if "sensitive" in c]
            if sensitive_cols:
                sensitive_features = oof_predictions[sensitive_cols]

            self._additional_metrics = AdditionalMetrics.compute(
                target,
                oof_preds,
                sample_weight,
                self._ml_task,
                sensitive_features,
                self._fairness_metric
                if self._ml_task != REGRESSION
                else f"{self._fairness_metric}@{self.get_metric_name()}",
                self._fairness_threshold,
                self._privileged_groups,
                self._underprivileged_groups,
                self._fairness_optimization,
            )
            if self._ml_task == BINARY_CLASSIFICATION:
                self._threshold = float(self._additional_metrics["threshold"])
        return self._additional_metrics

    def get_sensitive_features_names(self):
        metrics = self.get_additional_metrics()
        fm = metrics.get("fairness_metrics", {})
        return [i for i in list(fm.keys()) if i != "fairness_optimization"]

    def get_fairness_metric(self, col_name):
        metrics = self.get_additional_metrics()
        fm = metrics.get("fairness_metrics", {})
        return fm.get(col_name, {}).get("fairness_metric_value")

    def get_fairness_optimization(self):
        metrics = self.get_additional_metrics()
        fm = metrics.get("fairness_metrics", {})
        return fm.get("fairness_optimization", {})

    def get_worst_fairness(self):
        # We have fairness metrics per sensitive feature.
        # The worst fairness metric is:
        # - for ratio metrics, the lowest fairness value from all sensitive features
        # - for difference metrics, the highest fairness value from all sensitive features
        # It is needed as bias mitigation stop criteria.

        metrics = self.get_additional_metrics()

        fm = metrics.get("fairness_metrics", {})
        worst_value = None
        for col_name, values in fm.items():
            if col_name == "fairness_optimization":
                continue
            if "ratio" in self._fairness_metric.lower():
                if worst_value is None:
                    worst_value = values.get("fairness_metric_value", 0)
                else:
                    worst_value = min(
                        worst_value, values.get("fairness_metric_value", 0)
                    )
            else:
                if worst_value is None:
                    worst_value = values.get("fairness_metric_value", 1)
                else:
                    worst_value = max(
                        worst_value, values.get("fairness_metric_value", 1)
                    )

        return worst_value

    def get_best_fairness(self):
        # We have fairness metrics per sensitive feature.
        # The best fairness metric is:
        # - for ratio metrics, the highest fairness value from all sensitive features
        # - for difference metrics, the lowest fairness value from all sensitive features
        # It is needed as bias mitigation stop criteria.

        metrics = self.get_additional_metrics()
        fm = metrics.get("fairness_metrics", {})
        best_value = None
        for col_name, values in fm.items():
            if col_name == "fairness_optimization":
                continue
            if "ratio" in self._fairness_metric.lower():
                if best_value is None:
                    best_value = values.get("fairness_metric_value", 0)
                else:
                    best_value = max(best_value, values.get("fairness_metric_value", 0))
            else:
                if best_value is None:
                    best_value = values.get("fairness_metric_value", 1)
                else:
                    best_value = min(best_value, values.get("fairness_metric_value", 1))

        return best_value

    def is_fair(self):
        if self._is_fair is not None:
            return self._is_fair
        metrics = self.get_additional_metrics()
        fm = metrics.get("fairness_metrics", {})
        for col, m in fm.items():
            if col == "fairness_optimization":
                continue
            if not m.get("is_fair", True):
                self._is_fair = False
                return False
        self._is_fair = True
        return True

    def save(self, results_path, model_subpath):
        start_time = time.time()
        model_path = resolve_artifact_path(results_path, model_subpath)
        logger.info(f"Save the model {model_path}")

        type_of_predictions = (
            "validation" if "k_folds" not in self.validation_params else "out_of_folds"
        )
        predictions_fname = portable_artifact_path(
            model_subpath, f"predictions_{type_of_predictions}.csv"
        )
        self._oof_predictions_fname = resolve_artifact_path(results_path, predictions_fname)
        predictions = self.get_out_of_folds()
        predictions.to_csv(self._oof_predictions_fname, index=False)

        fold_predictions = self.get_validation_predictions()
        validation_predictions_fname = None
        if fold_predictions is not None:
            validation_predictions_fname = portable_artifact_path(
                model_subpath, "predictions_validation_folds.csv"
            )
            self._validation_predictions_fname = resolve_artifact_path(
                results_path, validation_predictions_fname
            )
            fold_predictions.to_csv(self._validation_predictions_fname)

        saved = [portable_artifact_path(model_subpath, l.get_fname()) for l in self.learners]

        with open(os.path.join(model_path, "framework.json"), "w") as fout:
            preprocessing = [p.to_json() for p in self.preprocessings]
            learners_params = [learner.get_params() for learner in self.learners]

            desc = {
                "uid": self.uid,
                "name": self._name,
                "preprocessing": preprocessing,
                "learners": learners_params,
                "params": self.params,
                "saved": saved,
                "predictions_fname": predictions_fname,
                "validation_predictions_fname": validation_predictions_fname,
                "validation_score_aggregation": ("mean_inner_fold" if self.params.get("nested_validation")
                    else "mean_fold" if fold_predictions is not None else "pooled_oof"),
                "metric_name": self.get_metric_name(),
                "final_loss": self.get_final_loss(),
                "train_time": self.get_train_time(),
                "is_stacked": self._is_stacked,
                "joblib_version": joblib.__version__,
            }
            if self._validation_models is not None:
                desc["validation_models"] = self._validation_models
                desc["tfm_full_context"] = self._tfm_full_context
            desc["final_loss"] = str(desc["final_loss"])
            if self._threshold is not None:
                desc["threshold"] = self._threshold
            if self._single_prediction_time is not None:
                desc["single_prediction_time"] = self._single_prediction_time
                desc["prediction_time_by_model"] = getattr(self, "_prediction_time_by_model", {})
            fout.write(json.dumps(desc, indent=4, cls=MLJSONEncoder))

        learning_curve_metric = self.learners[0].get_metric_name()
        if learning_curve_metric is None:
            learning_curve_metric = self.get_metric_name()

        if not self.params.get("nested_validation"):
            LearningCurves.plot(
                ([l["name"] for l in self._validation_models["learners"]]
                 if self._validation_models is not None else [l.name for l in self.learners]),
                learning_curve_metric,
                model_path,
                trees_in_iteration=self.additional_params.get("trees_in_step"),
            )

        # call additional metics just to be sure they are computed
        self._additional_metrics = self.get_additional_metrics()

        AdditionalMetrics.save(
            self._additional_metrics, self._ml_task, self.model_markdown(), model_path
        )

        with open(os.path.join(model_path, "status.txt"), "w") as fout:
            fout.write("ALL OK!")
        # I'm adding save time to total train time
        # there is always save after the training
        self.train_time += time.time() - start_time

    def model_markdown(self):
        long_name = AlgorithmsRegistry.get_long_name(
            self._ml_task, self.learner_params["model_type"]
        )
        short_name = self.learner_params["model_type"]
        desc = f"# Summary of {self.get_name()}\n\n"

        desc += "[<< Go back](../README.md)\n\n"

        if long_name == short_name:
            desc += f"\n## {short_name}\n"
        else:
            desc += f"\n## {long_name} ({short_name})\n"
        for k, v in self.learner_params.items():
            if k in ["model_type", "ml_task", "seed"]:
                continue
            desc += f"- **{k}**: {v}\n"
        desc += "\n## Validation\n"
        for k, v in self.validation_params.items():
            if "path" not in k:
                desc += f" - **{k}**: {v}\n"
        desc += "\n## Optimized metric\n"
        metric_name = self.get_metric_name()
        averaging = {
            "f1_micro": "micro",
            "f1_macro": "macro",
            "f1_weighted": "weighted",
            **{
                name: average
                for name, (_, average) in FBETA_METRICS.items()
                if average is not None
            },
        }.get(metric_name)
        if metric_name in ("f1", "f2", "f0.5"):
            averaging = (
                "micro" if self._ml_task == MULTICLASS_CLASSIFICATION
                else "binary positive-class"
            )
        desc += (
            f"{metric_name} ({averaging} averaging)\n"
            if averaging else f"{metric_name}\n"
        )
        if self.params.get("nested_validation"):
            nested = self.params['nested_validation']
            sign = -1 if Metric.optimize_negative(metric_name) else 1
            outer_description = ('outer predictions' if nested.get('validation_leakage') else 'untouched outer predictions')
            desc += (f"\nMean outer-fold {metric_name}: **{sign * nested['outer_mean_loss']:.6f}**.\n"
                     f"\nInner CV ranks candidates; {outer_description} determine ensemble weights. "
                     "Learning curves are retained under each outer fold's inner model.\n"
                     "\n[Split and refit audit](nested-validation.json).\n")
        elif self._validation_predictions_fname is not None:
            sign = -1 if Metric.optimize_negative(metric_name) else 1
            desc += f"\nMean fold {metric_name}: **{sign * self.get_final_loss():.6f}**.\n"
            desc += (
                "\nSelection uses the arithmetic mean of the scores from all folds "
                "and repeats. Additional metrics below use predictions averaged "
                "across repeats.\n"
            )
        features = self.preprocessing_params.get('shared_nested_features', {})
        if features.get('version') == 'five_fold_unanimous_v1':
            from html import escape
            symbols = {'sum': '+', 'diff': '-', 'multiply': '*', 'ratio': '/'}
            def cell(value):
                return escape(str(value)).replace('|', '&#124;').replace('\n', ' ')
            desc += "\n## Golden Features\n\n"
            desc += "| Feature | Formula | Discovery count |\n| --- | --- | --- |\n"
            for formula in features['formulas']:
                if features.get('retained') is not None and formula['column'] not in features['retained']:
                    continue
                expression = f"{formula['feature1']} {symbols[formula['operation']]} {formula['feature2']}"
                desc += (f"| {cell(formula['column'])} | {cell(expression)} | "
                         f"{formula['occurrences']}/5 |\n")
            desc += ("\nGolden Features were selected in all five discovery folds using all training labels. "
                     "The shared formulas make validation scores exploratory. "
                     "[Golden Features discovery audit](../golden_features_recurrence/discovery.json).\n")
        shared = self.params.get("shared_boosting")
        if self._neural_seed_count > 1:
            desc += (
                f"\n{self._neural_seed_count} training seeds with equal prediction weights. "
                "Seed predictions are averaged within each validation fold before scoring.\n"
            )
            for report in self.params.get("neural_seed_reports", []):
                desc += f"\nSeed {report['seed']}: shared epoch **{report['selected_epoch']}** across folds and repeats.\n"
        for algorithm, key in [("RealMLP", "shared_realmlp"), ("TabM", "shared_tabm")]:
            shared_neural = self.params.get(key)
            if shared_neural:
                desc += (
                    f"\nShared {algorithm} epoch: **{shared_neural['selected_epoch']}** "
                    "across all folds and repeats. "
                    f"[Selection curve]({key}_scores.csv).\n"
                )
        if shared:
            desc += "\n## Shared boosting selection\n\n"
            desc += f"All folds use {shared['selected_rounds']} boosting rounds. "
            desc += f"Mean fold {metric_name}: {shared['mean_fold_score']:.6f}; "
            desc += f"pooled OOF {metric_name}: {shared['pooled_score']:.6f}. "
            desc += "Selection uses mean fold performance across all repeats. "
            desc += "[Selection curve](shared_boosting_scores.csv) and [fold details](shared_boosting.json).\n"
        desc += "\n## Training time\n"
        desc += f"\n{np.round(self.train_time,1)} seconds\n"
        discovery = self.preprocessing_params.get("feature_discovery")
        if discovery:
            desc += "\n## Feature discovery\n\n"
            desc += f"Parent model: {discovery['parent_model']}.\n\n"
            for i, preprocessing in enumerate(self.preprocessings):
                if preprocessing._feature_discovery is not None:
                    desc += f"\n### Learner {i + 1}\n\n"
                    desc += preprocessing._feature_discovery.markdown()
        if short_name in ["RealMLP", "TabM"]:
            desc += f"\n## {short_name} training details\n\n"
            desc += "Permutation importance uses logloss for classification and MSE for regression. SHAP is not enabled.\n\n"
            for learner in self.learners:
                info = getattr(learner, "training_info", {})
                desc += f"- {learner.name}: architecture {info.get('hidden_sizes')}, "
                desc += f"best epoch {info.get('best_epoch')}, completed epochs {info.get('completed_epochs')}, "
                desc += f"stop reason {info.get('stop_reason')}, stopping metric {info.get('stopping_metric')}. "
                desc += f"[Resource estimates and history]({learner.name}_training.log.json)\n"
        if short_name in ["Kumo", "TabICLv2"]:
            desc += "\n## In-context inference\n\n"
            desc += "Saved artifacts retain labeled training context. SHAP is not enabled.\n\n"
            if self._tfm_full_context is not None:
                desc += (f"Validation uses {self._tfm_full_context['validation_learners']} CV learners; "
                         f"inference uses one learner with all {self._tfm_full_context['context_rows']} "
                         "training rows. OOF predictions and selection scores remain from CV. "
                         "Fold artifacts are retained under validation_models in framework.json.\n\n")
            for learner in self.learners:
                info = getattr(learner, "training_info", {})
                precision = info.get(
                    "precision", "fp16" if info.get("device", "").startswith("cuda") else "fp32"
                )
                desc += f"- {learner.name}: {info.get('context_rows')} context rows from {info.get('training_rows')} training rows, {info.get('num_estimators')} estimators, {info.get('device')}, {precision}. "
                desc += f"[Checkpoint and resource details]({learner.name}_training.log.json)\n"
        return desc

    @staticmethod
    def load(results_path, model_subpath, lazy_load=True):
        model_path = resolve_artifact_path(results_path, model_subpath)
        logger.info(f"Loading model framework from {model_path}")

        with open(os.path.join(model_path, "framework.json")) as file:
            json_desc = json.load(file)

        from supervised.utils.native_compatibility import require_algorithm

        require_algorithm(json_desc["params"]["learner"]["model_type"], "loading a saved model")

        joblib_version_computer = joblib.__version__
        joblib_version_framework = json_desc.get("joblib_version")

        if (
            joblib_version_framework is not None
            and joblib_version_computer != joblib_version_framework
        ):
            raise AutoMLException(
                f"Joblib version mismatch. Computer: {joblib_version_computer}, Framework: {joblib_version_framework}. Change to Framework version!"
            )

        mf = ModelFramework(json_desc["params"])
        mf._validation_models = json_desc.get("validation_models")
        mf._tfm_full_context = json_desc.get("tfm_full_context")
        mf.uid = json_desc.get("uid", mf.uid)
        mf._name = json_desc.get("name", mf._name)
        mf._threshold = json_desc.get("threshold")
        mf.train_time = json_desc.get("train_time", mf.train_time)
        final_loss = json_desc.get("final_loss", mf.final_loss)
        # Older framework files serialize losses as strings. Resumed training
        # compares them with the numeric losses of newly trained models.
        mf.final_loss = None if final_loss is None else float(final_loss)
        mf.metric_name = json_desc.get("metric_name", mf.metric_name)
        mf._is_stacked = json_desc.get("is_stacked", mf._is_stacked)
        mf._single_prediction_time = json_desc.get(
            "single_prediction_time", mf._single_prediction_time
        )
        mf._prediction_time_by_model = json_desc.get("prediction_time_by_model", {})
        fold_predictions_fname = json_desc.get("validation_predictions_fname")
        if fold_predictions_fname is not None:
            mf._validation_predictions_fname = resolve_artifact_path(
                results_path, fold_predictions_fname
            )
        predictions_fname = json_desc.get("predictions_fname")
        if predictions_fname is not None:
            mf._oof_predictions_fname = resolve_artifact_path(
                results_path, predictions_fname
            )

        mf.learners = []
        for learner_desc, learner_subpath in zip(
            json_desc.get("learners"), json_desc.get("saved")
        ):
            learner_path = resolve_artifact_path(results_path, learner_subpath)
            l = AlgorithmFactory.load(learner_desc, learner_path, lazy_load)
            mf.learners += [l]

        mf.preprocessings = []
        for p in json_desc.get("preprocessing"):
            ps = Preprocessing()
            ps.from_json(p, results_path)
            mf.preprocessings += [ps]

        return mf
