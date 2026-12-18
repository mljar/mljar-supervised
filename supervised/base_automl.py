import json
import logging
import os
import shutil
import time
import types
import uuid
import warnings
from abc import ABC
from copy import deepcopy

import joblib
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator
from sklearn.metrics import accuracy_score, r2_score
from sklearn.utils.validation import check_array
from tabulate import tabulate

from supervised import __version__
from supervised.algorithms.registry import (
    BINARY_CLASSIFICATION,
    MULTICLASS_CLASSIFICATION,
    REGRESSION,
    AlgorithmsRegistry,
)
from supervised.callbacks.early_stopping import EarlyStopping
from supervised.callbacks.total_time_constraint import TotalTimeConstraint
from supervised.ensemble import Ensemble
from supervised.exceptions import AutoMLException, NotTrainedException, ResourceAdmissionError, BudgetExceededError, CandidateValidationError
from supervised.fairness.report import FairnessReport
from supervised.model_framework import ModelFramework
from supervised.prediction import PredictionContext
from supervised.preprocessing.exclude_missing_target import ExcludeRowsMissingTarget
from supervised.preprocessing.feature_discovery_transformer import (
    FeatureDiscovery, check_dependencies as check_discovery_dependencies,
    supported_validation as discovery_supports_validation,
)
# disable EDA
# from supervised.preprocessing.eda import EDA
from supervised.preprocessing.preprocessing_utils import PreprocessingUtils
from supervised.tuner.data_info import DataInfo
from supervised.tuner.algorithm_early_stopping import AlgorithmEarlyStopping
from supervised.tuner.mljar_tuner import MljarTuner
from supervised.tuner.time_controller import TimeController
from supervised.tuner.stacking_cost import StackingCostHistory
from supervised.utils.automl_plots import AutoMLPlots
from supervised.utils.config import LOG_LEVEL
from supervised.utils.data_validation import (
    check_bool,
    check_greater_than_zero_integer,
    check_greater_than_zero_integer_or_float,
    check_integer,
    check_positive_integer,
)
from supervised.utils.jsonencoder import MLJSONEncoder
from supervised.utils.leaderboard_plots import LeaderboardPlots
from supervised.utils.metric import Metric, UserDefinedEvalMetric
from supervised.utils.training_console import TrainingConsole, step_label
from supervised.utils.report_structured import (
    AUTOMATION_CONSOLE_TEXT,
    AUTOMATION_DISCLOSURE_TEXT,
    build_compact_view,
    build_structured_report,
    get_report_loss,
    save_structured_report,
    to_markdown,
)
from supervised.utils.report_html import REPORT_STYLE, REPORT_BRAND_LOGO, style_report_content
from supervised.utils.utils import Store, dump_data, load_data
from supervised.utils import native_compatibility
from supervised.utils.artifact_paths import resolve_artifact_path
from supervised.exceptions import NativeCompatibilityError

logger = logging.getLogger(__name__)
logger.setLevel(LOG_LEVEL)


class BaseAutoML(BaseEstimator, ABC):
    """
    Automated Machine Learning for supervised tasks (binary classification, multiclass classification, regression).
    Warning: This class should not be used directly. Use derived classes instead.
    """

    def __init__(self):
        logger.debug("BaseAutoML.__init__")
        self._training_store = None
        self._native_compatibility = None
        self._mode = None
        self._ml_task = None
        self._results_path = None
        self._total_time_limit = None
        self._model_time_limit = None
        self._algorithms = []
        self._train_ensemble = False
        self._stack_models = False
        self._eval_metric = None
        self._validation_strategy = None
        self._auto_cv_policy = None
        self._ensemble_family_policy = None
        self._verbose = None
        self._explain_level = None
        self._golden_features = None
        self._feature_discovery = None
        self._features_selection = None
        self._start_random_models = None
        self._hill_climbing_steps = None
        self._top_models_to_improve = None
        self._random_state = 1234
        self._models = []  # instances of iterative learner framework or ensemble
        self._best_model = None
        self._verbose = True
        self._threshold = None  # used only in classification
        self._metrics_details = None
        self._max_metrics = None
        self._confusion_matrix = None
        self._X_path, self._y_path = None, None
        self._data_info = None
        self._model_subpaths = []
        self._stacked_models = None
        self._fit_level = None
        self._start_time = time.time()
        self._time_ctrl = None
        self._all_params = {}
        self._algorithm_early_stopping = None
        # https://scikit-learn.org/stable/developers/develop.html#universal-attributes
        self.n_features_in_ = None  # for scikit-learn api
        self.tuner = None
        self._boost_on_errors = None
        self._kmeans_features = None
        self._mix_encoding = None
        self._max_single_prediction_time = None
        self._optuna_time_budget = None
        self._optuna_init_params = {}
        self._fairness_metric = None
        self._fairness_threshold = None
        self._privileged_groups = []
        self._underprivileged_groups = []
        self._optuna_verbose = True
        self._n_jobs = -1
        self._id = str(uuid.uuid4())

    def _get_tuner_params(
        self, start_random_models, hill_climbing_steps, top_models_to_improve
    ):
        return {
            "start_random_models": start_random_models,
            "hill_climbing_steps": hill_climbing_steps,
            "top_models_to_improve": top_models_to_improve,
        }

    def _check_can_load(self):
        """Checks if AutoML can be loaded from a folder"""
        if self.results_path is not None:
            # Dir exists and can be loaded
            if os.path.exists(self.results_path) and os.path.exists(
                os.path.join(self.results_path, "params.json")
            ):
                self.load(self.results_path)
                self._results_path = self.results_path

    def load(self, path):
        native_compatibility.require_compatible(context="loading an AutoML run")
        logger.info("Loading AutoML models ...")
        try:
            with open(os.path.join(path, "params.json")) as file:
                params = json.load(file)

            self._model_subpaths = params["saved"]
            self._mode = params.get("mode", self._mode)
            self._ml_task = params.get("ml_task", self._ml_task)
            # The loaded directory is the source of truth. Serialized results_path
            # can be stale or intentionally rewritten for packaged app bundles.
            self._results_path = path
            self._total_time_limit = params.get(
                "total_time_limit", self._total_time_limit
            )
            self._model_time_limit = params.get(
                "model_time_limit", self._model_time_limit
            )
            self._algorithms = params.get("algorithms", self._algorithms)
            self._requested_algorithms = params.get("requested_algorithms", self._algorithms)
            # Historical evidence is for reporting only, never an admission cache.
            self._native_compatibility = params.get("native_compatibility")
            self._native_diagnostic = ""
            self.custom_params = params.get("custom_params", getattr(self, "custom_params", None))
            if self.custom_params is None and params.get("realmlp_params") is not None:
                self.custom_params = {"realmlp": params["realmlp_params"]}
            self._train_ensemble = params.get("train_ensemble", self._train_ensemble)
            self._stack_models = params.get("stack_models", self._stack_models)
            self._eval_metric = params.get("eval_metric", self._eval_metric)
            self._validation_strategy = params.get(
                "validation_strategy", self._validation_strategy
            )
            self._auto_cv_policy = params.get("auto_cv_policy")
            self._ensemble_family_policy = params.get("ensemble_family_policy")
            self._verbose = params.get("verbose", self._verbose)
            self._explain_level = params.get("explain_level", self._explain_level)
            self._golden_features = params.get("golden_features", self._golden_features)
            self._feature_discovery = params.get("feature_discovery", False)
            self._features_selection = params.get(
                "features_selection", self._features_selection
            )
            self._start_random_models = params.get(
                "start_random_models", self._start_random_models
            )
            self._hill_climbing_steps = params.get(
                "hill_climbing_steps", self._hill_climbing_steps
            )
            self._top_models_to_improve = params.get(
                "top_models_to_improve", self._top_models_to_improve
            )
            self._boost_on_errors = params.get("boost_on_errors", self._boost_on_errors)
            self._kmeans_features = params.get("kmeans_features", self._kmeans_features)
            self._mix_encoding = params.get("mix_encoding", self._mix_encoding)
            self._max_single_prediction_time = params.get(
                "max_single_prediction_time", self._max_single_prediction_time
            )
            self._n_jobs = params.get("n_jobs", self._n_jobs)
            self._random_state = params.get("random_state", self._random_state)
            stacked_models = params.get("stacked")

            best_model_name = params.get("best_model")
            load_on_predict = params.get("load_on_predict")
            self._fit_level = params.get("fit_level")
            load_models = self._model_subpaths
            if load_on_predict is not None and self._fit_level == "finished":
                load_models = load_on_predict
                # just in case there is check for which models should be loaded
                # fix https://github.com/mljar/mljar-supervised/issues/395
                models_needed = self.models_needed_on_predict(best_model_name)
                # join them and return unique list
                load_models = list(np.unique(load_models + models_needed))

            # Loading/resuming replaces the runtime models, including when fit
            # is retried on the same instance after an interruption.
            # Check the complete saved dependency graph before restoring objects.
            for model_subpath in load_models:
                framework_path = os.path.join(resolve_artifact_path(path, model_subpath), "framework.json")
                if os.path.exists(framework_path):
                    with open(framework_path) as file:
                        description = json.load(file)
                    native_compatibility.require_algorithm(
                        description["params"]["learner"]["model_type"],
                        f"loading saved model {model_subpath}",
                    )
            self._models = []
            self._stacked_models = None
            models_map = {}

            for model_subpath in load_models:
                if model_subpath.endswith("Ensemble") or model_subpath.endswith(
                    "Ensemble_Stacked"
                ):
                    ens = Ensemble.load(path, model_subpath, models_map)
                    self._models += [ens]
                    models_map[ens.get_name()] = ens
                else:
                    # Finished runs can contain many GPU folds. Load metadata
                    # now; each learner reloads its artifact only when needed.
                    m = ModelFramework.load(path, model_subpath, lazy_load=True)
                    self._models += [m]
                    models_map[m.get_name()] = m

            self._best_model = None
            if best_model_name is not None:
                self._best_model = models_map.get(best_model_name)

            if stacked_models is not None and (
                self._best_model._is_stacked or self._fit_level != "finished"
            ):
                self._stacked_models = []
                for stacked_model_name in stacked_models:
                    self._stacked_models += [models_map[stacked_model_name]]

            data_info_path = os.path.join(path, "data_info.json")
            with open(data_info_path, "r") as file:
                self._data_info = json.load(file)
            self.n_features_in_ = self._data_info["n_features"]

            if "n_classes" in self._data_info:
                self.n_classes = self._data_info["n_classes"]

        except NativeCompatibilityError:
            raise
        except Exception as e:
            raise AutoMLException(f"Cannot load AutoML directory. {str(e)}")

    def get_leaderboard(
        self, filter_random_feature=False, original_metric_values=False, for_report=False
    ):
        ldb = {
            "name": [],
            "model_type": [],
            "is_stacked": [],
            "metric_type": [],
            "metric_value": [],
            "train_time": [],
        }
        if any(getattr(m, "params", {}).get("shared_boosting") for m in self._models):
            ldb["mean_fold_metric_value"] = []
            ldb["selected_boosting_rounds"] = []
        if not for_report and any(getattr(m, 'params', {}).get('nested_validation') for m in self._models):
            ldb['validation_score_source'] = []
            ldb['outer_metric_value'] = []
        if self._max_single_prediction_time is not None:
            ldb["single_prediction_time"] = []

        sensitive_features_names = []
        if self._fairness_metric is not None and len(self._models):
            sensitive_features_names = self._models[0].get_sensitive_features_names()
            ldb["fairness_metric"] = []
            for sf in sensitive_features_names:
                ldb[f"fairness_{sf}"] = []
            ldb["is_fair"] = []

        for m in self._models:
            # filter model with random feature
            if filter_random_feature and "RandomFeature" in m.get_name():
                continue
            ldb["name"] += [m.get_name()]
            ldb["model_type"] += [m.get_type()]
            ldb["is_stacked"] += [bool(m._is_stacked)]
            ldb["metric_type"] += [self._eval_metric]
            ldb["metric_value"] += [get_report_loss(m) if for_report else m.get_final_loss()]
            ldb["train_time"] += [np.round(m.get_train_time(), 2)]
            if 'validation_score_source' in ldb:
                nested = getattr(m, 'params', {}).get('nested_validation')
                ldb['validation_score_source'].append(nested.get('score_source', 'mean_inner_cv') if nested else 'outer_ensemble_selection')
                value = nested['outer_mean_loss'] if nested else m.get_final_loss()
                if original_metric_values and Metric.optimize_negative(self._eval_metric):
                    value = -value
                ldb['outer_metric_value'].append(value)
            if "mean_fold_metric_value" in ldb:
                shared = getattr(m, "params", {}).get("shared_boosting", {})
                value = shared.get("mean_fold_score")
                if value is not None and not original_metric_values and Metric.optimize_negative(self._eval_metric):
                    value = -value
                ldb["mean_fold_metric_value"].append(value)
                ldb["selected_boosting_rounds"].append(shared.get("selected_rounds"))
            if self._max_single_prediction_time is not None:
                if m._single_prediction_time is not None:
                    ldb["single_prediction_time"] += [
                        np.round(m._single_prediction_time, 4)
                    ]
                else:
                    ldb["single_prediction_time"] += [None]
            if self._fairness_metric is not None:
                ldb["fairness_metric"] += [self._fairness_metric]
                for sf in sensitive_features_names:
                    ldb[f"fairness_{sf}"] += [m.get_fairness_metric(sf)]
                ldb["is_fair"] += [m.is_fair()]

        ldb = pd.DataFrame(ldb)
        # need to add argument for sorting
        # minimize_direction = m.get_metric().get_minimize_direction()
        # ldb = ldb.sort_values("metric_value", ascending=minimize_direction)

        if original_metric_values:
            if Metric.optimize_negative(self._eval_metric):
                ldb["metric_value"] *= -1.0

        return ldb

    def keep_model(self, model, model_subpath):
        if model is None:
            return

        if self._max_single_prediction_time is not None:
            # let's check the prediction time ...
            # load 2x because of model reloading during the training
            for _ in range(2):
                start_time = time.time()
                self._base_predict(self._one_sample, model)
                model._single_prediction_time = (
                    time.time() - start_time
                )  # prediction time on single sample
            # again release learners from models
            if "Ensemble" not in model.get_type():
                model.release_learners()

        self._models += [model]
        self._model_subpaths += [model_subpath]
        self.select_and_save_best()

        TrainingConsole(self).model(model)
        self._time_ctrl.log_time(
            model.get_name(), model.get_type(), self._fit_level, model.get_train_time()
        )

        self.tuner.add_key(model)

    def create_dir(self, model_path):
        if not os.path.exists(model_path):
            try:
                os.mkdir(model_path)
            except Exception as e:
                raise AutoMLException(f"Cannot create directory {model_path}. {str(e)}")

    def _expected_learners_cnt(self):
        try:
            repeats = self._validation_strategy.get("repeats", 1)
            folds = self._validation_strategy.get("k_folds", 1)
            return repeats * folds
        except Exception as e:
            pass
        return 1

    def _trial_configuration(self, params):
        return joblib.hash((AlgorithmEarlyStopping.configuration_key(params),
                            AlgorithmEarlyStopping.validation_key(params),
                            params.get("is_stacked", False), params.get("data_type")))

    def _stacking_descriptor(self, params):
        if not params.get("is_stacked"):
            return None
        info = self._data_info or {}
        inputs = dict(rows=info.get("rows"), columns=info.get("columns"),
                      cols=info.get("cols"),
                      stacked_models=[m.get_name() for m in self._stacked_models or []])
        return StackingCostHistory.descriptor(params, inputs)

    def train_model(self, params):
        self._configure_neural_seeds(params)
        params.pop("candidate_time_limit", None)
        if self._time_ctrl.pilots_deferred(params["learner"]["model_type"], self._fit_level):
            raise BudgetExceededError(
                "Two unaffordable first-fold pilots; deferring this algorithm for this stage.",
                phase="pilot_admission", completed_folds=0,
            )
        policy = self._algorithm_early_stopping
        budgeted = (policy is not None and policy.enabled
                    and self._fit_level not in ("simple_algorithms", "adjust_validation")
                    and self._total_time_limit is not None
                    and self._model_time_limit is None)
        if budgeted:
            allowance = self._time_ctrl.candidate_budget(
                params["learner"]["model_type"], self._fit_level,
                self._trial_configuration(params),
            )
            if allowance <= 0:
                raise BudgetExceededError("No affordable exploration allowance remains.",
                                          phase="admission", allowance=allowance,
                                          reason_code="exploration_allowance_exhausted")
            params["candidate_time_limit"] = allowance
        expected_time = None
        if self._fit_level == "feature_discovery":
            expected_time = params.get("feature_discovery_expected_time")
        if params.get("neural_seed_count", 1) > 1:
            expected_time = self._neural_training_estimate(params)
        # do we have enough time to train?
        # if not, skip
        if not self._time_ctrl.enough_time(
            params["learner"]["model_type"], self._fit_level, expected_time=expected_time
        ):
            raise BudgetExceededError("Insufficient scheduling budget to start this candidate.",
                                      phase="admission", completed_folds=0)
        # let's create directory to log all training artifacts
        results_path, model_subpath = self._results_path, params["name"]
        model_path = os.path.join(results_path, model_subpath)
        self.create_dir(model_path)

        # prepare callbacks
        early_stop = EarlyStopping(
            {"metric": {"name": self._eval_metric}, "log_to_dir": model_path}
        )

        # Routine runtime limits apply between completed folds.
        params["max_time_for_learner"] = None

        total_time_constraint = TotalTimeConstraint(
            {
                "total_time_limit": self._total_time_limit
                if self._model_time_limit is None
                else None,
                "total_time_start": self._start_time,
                "expected_learners_cnt": self._expected_learners_cnt() * params.get("neural_seed_count", 1),
            }
        )

        # create model framework
        mf = ModelFramework(
            params,
            callbacks=[early_stop, total_time_constraint],
            data_store=self._training_store,
            training_budget=self._time_ctrl.fold_budget(params.get("candidate_time_limit"), self.verbose_print),
        )

        # start training
        logger.info(
            f"Train model #{len(self._models)+1} / Model name: {params['name']}"
        )
        try:
            if params.get("neural_seed_count", 1) > 1:
                self.verbose_print(
                    f"{params['name']}: 3 training seeds, "
                    f"{self._expected_learners_cnt()} folds per seed; "
                    "one shared checkpoint per seed."
                )
            mf.train(results_path, model_subpath)
        except BaseException:
            # A failed fit may leave a partially constructed GPU learner alive
            # through its traceback/callbacks. Release it before the next fit.
            mf.release_learners()
            raise

        # keep info about the model
        self.keep_model(mf, model_subpath)

        # save the model
        mf.save(results_path, model_subpath)
        self._save_model_blueprint(model_subpath)

        if self._fit_level == "stack":
            folds = len(mf.learners)
            self._time_ctrl.stacking_cost.observe(
                params["name"], self._stacking_descriptor(params), mf.get_train_time(),
                folds, folds, getattr(mf, "_budget_dimensions", None),
            )

        return True

    def verbose_print(self, msg):
        if self._verbose > 0:
            print(msg, flush=True)

    def _configure_neural_seeds(self, params):
        # RC9 spends the search budget on configurations, with one training
        # seed and a checkpoint shared across the configuration's CV folds.
        params["neural_seed_count"] = 1

    def _neural_training_estimate(self, params):
        """Reuse per-learner costs only for matching network and data shapes."""
        from supervised.tuner.stacking_cost import StackingCostHistory

        def signature(p):
            return StackingCostHistory.descriptor(p, {})

        current = signature(params)
        costs = []
        for model in self._models:
            if model.get_type() != params["learner"]["model_type"]:
                continue
            if signature(model.params) != current:
                continue
            completed = model.params.get("training_completion", {})
            if completed.get("status") == "trained" and completed.get("expected_folds", 0):
                costs.append(model.get_train_time() / completed["expected_folds"])
        if not costs:
            return None  # An unfamiliar configuration needs a first-fold measurement.
        return float(np.median(costs)) * self._expected_learners_cnt() * params["neural_seed_count"] * 1.2

    def ensemble_step(self, is_stacked=False):
        if self._train_ensemble and len(self._models) > 1:
            ensemble_subpath = "Ensemble_Stacked" if is_stacked else "Ensemble"
            ensemble_path = os.path.join(self._results_path, ensemble_subpath)
            self.create_dir(ensemble_path)

            self.ensemble = Ensemble(
                self._eval_metric,
                self._ml_task,
                is_stacked=is_stacked,
                max_single_prediction_time=self._max_single_prediction_time,
                fairness_metric=self._fairness_metric,
                fairness_threshold=self._fairness_threshold,
                privileged_groups=self._privileged_groups,
                underprivileged_groups=self._underprivileged_groups,
                min_new_model_improvement=0.01,
                validation_score_aggregation="mean_fold",
                family_policy=self._ensemble_family_policy,
            )
            (
                oofs,
                target,
                sample_weight,
                sensitive_features,
            ) = self.ensemble.get_oof_matrix(self._models, self._stacked_models)
            self.ensemble.fit(oofs, target, sample_weight, sensitive_features)
            self.keep_model(self.ensemble, ensemble_subpath)
            self.ensemble.save(self._results_path, ensemble_subpath)
            self._save_model_blueprint(ensemble_subpath)
            return True
        return False

    def _save_model_blueprint(self, model_subpath):
        if self._explain_level != 2:
            return
        from supervised.utils.blueprint import save_blueprints

        try:
            save_blueprints(
                self._results_path,
                [model_subpath],
                {"stacked": [m.get_name() for m in self._stacked_models or []]},
            )
        except (OSError, ValueError, TypeError) as exc:
            warnings.warn(f"Could not generate model blueprints: {exc}", RuntimeWarning)

    def can_we_stack_them(self, y):
        # if multiclass and too many classes then No
        return True

    def get_stacked_data(self, X, mode="training", prediction_context=None):
        # mode can be `training` or `predict`
        if self._stacked_models is None:
            return X
        if mode != "training" and prediction_context is None:
            with PredictionContext() as context:
                return self.get_stacked_data(X, mode, prediction_context=context)
        all_oofs = []
        for m in self._stacked_models:
            oof = None
            if mode == "training":
                oof = m.get_out_of_folds()
            else:
                oof = prediction_context.predict(m, X)
                if self._ml_task == BINARY_CLASSIFICATION:
                    cols = [f for f in oof.columns if "prediction" in f]
                    if len(cols) == 2:
                        # Match the binary OOF schema from ModelFramework.predictions.
                        # KMeans and other preprocessors retain these training names.
                        class_names = [c[len("prediction_"):] for c in cols]
                        column = "prediction"
                        if not ("0" in class_names and "1" in class_names):
                            column = (
                                f"prediction_0_for_{class_names[0]}_1_for_{class_names[1]}"
                            )
                        oof = pd.DataFrame({column: oof[cols[1]]})

            cols = [f for f in oof.columns if "prediction" in f]
            oof = oof[cols].copy()
            oof.columns = [f"{m.get_name()}_{c}" for c in cols]
            all_oofs += [oof]

        X_stacked = pd.concat([X.reset_index(drop=True)] + all_oofs, axis=1)
        X_stacked.index = X.index.copy()
        return X_stacked

    def _perform_model_stacking(self):
        if self._stacked_models is not None:
            return

        from supervised.tuner.stacking import select_stacking_models

        self._stacked_models = select_stacking_models(
            self._models, require_fair=self._fairness_metric is not None
        )

    def get_stacking_minimum_time_needed(self):
        try:
            ldb = self.get_leaderboard(filter_random_feature=True)
            ldb = ldb.sort_values(by="metric_value", ascending=True)
            return min(2.0 * ldb.iloc[0]["train_time"], 60)
        except Exception as e:
            return 60

    def prepare_for_stacking(self):
        # print("Stacked models ....")
        # do we have enough models?
        if len(self._models) < 5:
            return
        # do we have time?
        if self._total_time_limit is not None:
            time_left = self._total_time_limit - (time.time() - self._start_time)
            # we need some time to start stacking
            # it should be at least 60 seconds for larger data
            # but for small data it can be less
            if time_left < self.get_stacking_minimum_time_needed():
                return
        # too many classes and models
        if self._ml_task == MULTICLASS_CLASSIFICATION:
            if self.n_classes * len(self._models) > 1000:
                return
        # if we are training with sensitive features
        # then we will stack only fair models
        # if there are no fair models then we skip this step
        if self._fairness_metric is not None:
            if not [m for m in self._models if m.is_fair()]:
                self.verbose_print("Skip stacking. We can stack only fair models.")
                return

        self._perform_model_stacking()

        X_stacked_path = os.path.join(self._results_path, "X_stacked.data")
        if self._training_store.contains(X_stacked_path):
            return

        X = load_data(self._X_path, store=self._training_store)
        org_columns = X.columns.tolist()
        X_stacked = self.get_stacked_data(X)
        new_columns = X_stacked.columns.tolist()
        added_columns = [c for c in new_columns if c not in org_columns]

        # save stacked train data
        dump_data(X_stacked_path, X_stacked, store=self._training_store)

        """
        # resue old params
        for m in self._stacked_models:
            # print(m.get_type())
            # use only Xgboost, LightGBM and CatBoost as stacked models
            if m.get_type() not in ["Xgboost", "LightGBM", "CatBoost"]:
                continue
            params = copy.deepcopy(m.params)
            params["validation"]["X_train_path"] = X_train_stacked_path
            params["name"] = params["name"] + "_Stacked"
            params["is_stacked"] = True
            # print(params)
            if "model_architecture_json" in params["learner"]:
                # the new model will be created with wider input size
                del params["learner"]["model_architecture_json"]
            if self._ml_task == REGRESSION:
                # scale added predictions in regression if the target was scaled (in the case of NN)
                target_preprocessing = params["preprocessing"]["target_preprocessing"]
                scale = None
                if "scale_log_and_normal" in target_preprocessing:
                    scale = "scale_log_and_normal"
                elif "scale_normal" in target_preprocessing:
                    scale = "scale_normal"
                if scale is not None:
                    for col in added_columns:
                        params["preprocessing"]["columns_preprocessing"][col] = [
                            scale]
            self.train_model(params)
        """

    def _save_data(self, X, y, sample_weight=None, cv=None, sensitive_features=None):
        # save information about original data
        self._save_data_info(X, y, sample_weight, sensitive_features)

        # handle drastic imbalance
        # assure at least 20 samples of each class
        # for binary and multiclass classification
        self._handle_drastic_imbalance(X, y, sample_weight, sensitive_features)

        # App generation must not retain the full training frame after fit.
        # Capture the same (possibly resampled) data that the old store exposed.
        from supervised.apps.metadata import _build_feature_schema

        self._data_info["app_feature_schema"] = _build_feature_schema(
            self, X, self._data_info["columns_values"], tolerate_errors=True
        )
        with open(os.path.join(self._results_path, "data_info.json"), "w") as fout:
            json.dump(self._data_info, fout, indent=4, cls=MLJSONEncoder)

        # prepare path for saving files
        self._X_path = os.path.join(self._results_path, "X.data")
        self._y_path = os.path.join(self._results_path, "y.data")
        self._sample_weight_path = None
        if sample_weight is not None:
            self._sample_weight_path = os.path.join(
                self._results_path, "sample_weight.data"
            )
            dump_data(
                self._sample_weight_path,
                pd.DataFrame({"sample_weight": sample_weight}),
                store=self._training_store,
            )
        self._sensitive_features_path = None
        if sensitive_features is not None:
            self._sensitive_features_path = os.path.join(
                self._results_path, "sensitive_features.data"
            )
            dump_data(
                self._sensitive_features_path,
                sensitive_features,
                store=self._training_store,
            )

        dump_data(self._X_path, X, store=self._training_store)

        if self._ml_task == MULTICLASS_CLASSIFICATION:
            y = y.astype(str)

        dump_data(self._y_path, pd.DataFrame({"target": y}), store=self._training_store)

        # set paths in validation parameters
        self._validation_strategy["X_path"] = self._X_path
        self._validation_strategy["y_path"] = self._y_path
        self._validation_strategy["results_path"] = self._results_path
        if sample_weight is not None:
            self._validation_strategy["sample_weight_path"] = self._sample_weight_path
        if sensitive_features is not None:
            self._validation_strategy[
                "sensitive_features_path"
            ] = self._sensitive_features_path

        if cv is not None:
            self._validation_strategy["cv_path"] = os.path.join(
                self._results_path, "cv.data"
            )
            joblib.dump(cv, self._validation_strategy["cv_path"])

        if self._max_single_prediction_time is not None:
            self._one_sample = X.iloc[:1].copy(deep=True)

    def _handle_drastic_imbalance(
        self, X, y, sample_weight=None, sensitive_features=None
    ):
        if (self._ml_task == REGRESSION or (self._validation_strategy or {}).get("nested_cv")
                or (self._auto_cv_policy or {}).get("fairness_cv")):
            # Duplicating rare rows before splitting would leak the same
            # observation into training and held-out folds.
            return
        classes, cnts = np.unique(y, return_counts=True)
        min_samples_per_class = 20
        if self._validation_strategy is not None:
            min_samples_per_class = max(
                min_samples_per_class, self._validation_strategy.get("k_folds", 0)
            )
        for i in range(len(classes)):
            if cnts[i] < min_samples_per_class:
                append_samples = min_samples_per_class - cnts[i]
                new_X = (
                    X[y == classes[i]]
                    .sample(n=append_samples, replace=True, random_state=1)
                    .reset_index(drop=True)
                )
                if sample_weight is not None:
                    new_sample_weight = (
                        sample_weight[y == classes[i]]
                        .sample(n=append_samples, replace=True, random_state=1)
                        .reset_index(drop=True)
                    )
                if sensitive_features is not None:
                    new_sensitive_features = (
                        sensitive_features[y == classes[i]]
                        .sample(n=append_samples, replace=True, random_state=1)
                        .reset_index(drop=True)
                    )
                for j in range(new_X.shape[0]):
                    X.loc[X.shape[0]] = new_X.loc[j]
                    y.loc[y.shape[0]] = classes[i]
                    if sample_weight is not None:
                        sample_weight.loc[
                            sample_weight.shape[0]
                        ] = new_sample_weight.loc[j]
                    if sensitive_features is not None:
                        sensitive_features.loc[
                            sensitive_features.shape[0]
                        ] = new_sensitive_features.loc[j]

    def _save_data_info(self, X, y, sample_weight=None, sensitive_features=None):
        target_is_numeric = pd.api.types.is_numeric_dtype(y)
        if self._ml_task == MULTICLASS_CLASSIFICATION:
            y = y.astype(str)

        columns_and_target_info = DataInfo.compute(X, y, self._ml_task)

        self.n_features_in_ = X.shape[1]
        self.n_classes = len(np.unique(y[~pd.isnull(y)]))

        self._data_info = {
            "columns": X.columns.tolist(),
            "rows": y.shape[0],
            "cols": X.shape[1],
            "target_is_numeric": target_is_numeric,
            "columns_info": columns_and_target_info["columns_info"],
            "columns_values": self._save_columns_values(X, columns_and_target_info["columns_info"]),
            "target_info": columns_and_target_info["target_info"],
            "n_features": self.n_features_in_,
            "is_sample_weighted": sample_weight is not None,
            "is_fairness_applied": sensitive_features is not None,
        }
        # Add n_classes if not regression
        if self._ml_task != REGRESSION:
            self._data_info["n_classes"] = self.n_classes

        if columns_and_target_info.get("num_class") is not None:
            self._data_info["num_class"] = columns_and_target_info["num_class"]
        data_info_path = os.path.join(self._results_path, "data_info.json")
        with open(data_info_path, "w") as fout:
            fout.write(json.dumps(self._data_info, indent=4, cls=MLJSONEncoder))

    def _save_columns_values(self, X, columns_info):
        values = {}
        for col, info in columns_info.items():
            if "categorical" not in info and "text_transform" not in info:
                continue
            non_null = X[col].dropna()
            if non_null.empty:
                continue
            unique_values = pd.Series([str(v) for v in pd.unique(non_null)]).tolist()
            if "few_categories" in info:
                values[col] = unique_values[:20]
        return values

    def save_progress(self, step=None, generated_params=None):
        if step is not None and generated_params is not None:
            self._all_params[step] = generated_params

        state = {}

        state["fit_level"] = self._fit_level
        state["time_controller"] = self._time_ctrl.to_json()
        state["all_params"] = self._all_params
        state["adjust_validation"] = self._adjust_validation
        state["ensemble_family_policy"] = self._ensemble_family_policy
        if self._algorithm_early_stopping is not None:
            state["algorithm_early_stopping"] = self._algorithm_early_stopping.to_json()

        fname = os.path.join(self._results_path, "progress.json")
        with open(fname, "w") as fout:
            fout.write(json.dumps(state, indent=4, cls=MLJSONEncoder))
        if self._algorithm_early_stopping is not None and self._algorithm_early_stopping.enabled:
            with open(os.path.join(self._results_path, "algorithm_early_stopping.json"), "w") as fout:
                json.dump(state["algorithm_early_stopping"], fout, indent=4, cls=MLJSONEncoder)
        skips = self._resource_skip_records()
        if skips:
            with open(os.path.join(self._results_path, "resource_skips.json"), "w") as fout:
                json.dump(skips, fout, indent=4, cls=MLJSONEncoder)
        budget_skips = self._budget_skip_records()
        if budget_skips:
            with open(os.path.join(self._results_path, "budget_skips.json"), "w") as fout:
                json.dump(budget_skips, fout, indent=4, cls=MLJSONEncoder)
        candidate_skips = self._candidate_skip_records()
        if candidate_skips:
            with open(os.path.join(self._results_path, "candidate_skips.json"), "w") as fout:
                json.dump(candidate_skips, fout, indent=4, cls=MLJSONEncoder)

    def _candidate_skip_records(self):
        return [dict(step=step, name=p["name"], **p["candidate_skip"])
                for step, candidates in self._all_params.items()
                for p in candidates if "candidate_skip" in p]

    def _budget_skip_records(self):
        return [dict(step=step, name=p["name"], **p["budget_skip"])
                for step, candidates in self._all_params.items()
                for p in candidates if "budget_skip" in p]

    def _no_models_message(self):
        """Error message for a run that produced no model.

        When the time budget was exhausted (or candidates were skipped
        because of it), say so explicitly: a bare "No models produced"
        sends users debugging their data when the fix is simply a larger
        ``total_time_limit`` (see issue #578).
        """
        start_time = self._start_time
        time_ctrl = getattr(self, "_time_ctrl", None)
        if time_ctrl is not None:
            start_time = min(start_time, time_ctrl._start_time)
        budget_exhausted = (
            self._total_time_limit is not None
            and time.time() - start_time >= self._total_time_limit
        )
        if budget_exhausted or self._budget_skip_records():
            return (
                "No models produced. The total_time_limit "
                f"({self._total_time_limit} seconds) was too small to train "
                "any model. Please increase total_time_limit and try again."
            )
        return (
            "No models produced. \nPlease check your data or"
            " submit a Github issue at https://github.com/mljar/mljar-supervised/issues/new."
        )

    def _resource_skip_records(self):
        return [dict(step=step, name=p["name"], **p["resource_skip"])
                for step, candidates in self._all_params.items()
                for p in candidates if "resource_skip" in p]

    def _resource_preflight(self, params):
        """Recheck a previously rejected identical configuration before preprocessing.

        Estimates are reused only for the same preprocessing/validation/learner
        configuration. Free memory is measured again; transient pressure is not
        an algorithm blacklist and smaller configurations get their own checks.
        """
        key = MljarTuner.get_params_key(params)
        for candidates in self._all_params.values():
            for previous in candidates:
                skip = previous.get("resource_skip")
                if (not skip or MljarTuner.get_params_key(previous) != key
                        or previous.get("learner") != params.get("learner")
                        or previous.get("custom_params") != params.get("custom_params")):
                    continue
                info = dict(skip["resources"])
                if info.get("reason") in {"training_rows", "features"}:
                    raise ResourceAdmissionError(skip["reason"], info)
                learner = dict(params["learner"], **params.get("custom_params", {}))
                from supervised.algorithms.realmlp_resources import (
                    available_memory, available_gpu_memory,
                )
                if "estimated_ram_bytes" in info:
                    free = available_memory()
                    budget = free * learner.get("memory_fraction", 0.6)
                    if learner.get("memory_limit_gb") is not None:
                        budget = min(budget, learner["memory_limit_gb"] * 1024**3)
                    info.update(available_ram_bytes=free, ram_budget_bytes=int(budget))
                    if info["estimated_ram_bytes"] > budget:
                        raise ResourceAdmissionError("Configuration still exceeds its RAM budget.", info)
                if info.get("estimated_vram_bytes", 0) and str(info.get("device", "")).startswith("cuda"):
                    free, total = available_gpu_memory(info["device"])
                    budget = free * learner.get("gpu_memory_fraction", 0.7)
                    if learner.get("gpu_memory_limit_gb") is not None:
                        budget = min(budget, learner["gpu_memory_limit_gb"] * 1024**3)
                    info.update(free_vram_bytes=free, total_vram_bytes=total,
                                vram_budget_bytes=int(budget))
                    if info["estimated_vram_bytes"] > budget:
                        raise ResourceAdmissionError("Configuration still exceeds its GPU memory budget.", info)
                return

    def load_progress(self):
        state = {}
        fname = os.path.join(self._results_path, "progress.json")
        if not os.path.exists(fname):
            return
        with open(fname, "r") as file:
            state = json.load(file)
        self._fit_level = state.get("fit_level", self._fit_level)
        self._all_params = state.get("all_params", self._all_params)
        self._time_ctrl = TimeController.from_json(state.get("time_controller"))
        self._adjust_validation = state.get("adjust_validation", False)
        self._ensemble_family_policy = state.get("ensemble_family_policy")
        policy = state.get("algorithm_early_stopping")
        # An old interrupted search must not silently adopt a new pruning policy.
        self._algorithm_early_stopping = (
            AlgorithmEarlyStopping.from_json(policy) if policy is not None
            else AlgorithmEarlyStopping(self._eval_metric, enabled=False)
        )

    def _report_algorithm_early_stopping(self):
        if self._algorithm_early_stopping is not None:
            for message in self._algorithm_early_stopping.messages():
                self.verbose_print(message)

    def _validate_X_predict(self, X):
        """Validate X whenever one tries to predict, apply, predict_proba"""
        # X = check_array(X, ensure_2d=False)
        X = np.atleast_2d(X)
        n_features = X.shape[1]
        if self.n_features_in_ != n_features:
            raise ValueError(
                f"Number of features of the model must match the input. Model n_features_in_ is {self.n_features_in_} and input n_features is {n_features}. Reshape your data."
            )

    # This method builds pandas.Dataframe from input. The input can be numpy.ndarray, matrix, or pandas.Dataframe
    # This method is used to build dataframes in `fit()` and in `predict`. That's the reason y can be None (`predict()` method)
    def _build_dataframe(self, X, y=None, sample_weight=None, sensitive_features=None):
        if X is None or X.shape[0] == 0:
            raise AutoMLException("Empty input dataset")
        # If Inputs are not pandas dataframes use scikit-learn validation for X array
        if not isinstance(X, pd.DataFrame):
            # Validate X as array
            X = check_array(X, ensure_2d=False, ensure_all_finite=False)
            # Force X to be 2D
            X = np.atleast_2d(X)
            # Create Pandas dataframe from np.arrays, columns get names with the schema: feature_{index}
            X = pd.DataFrame(
                X, columns=["feature_" + str(i) for i in range(1, len(X[0]) + 1)]
            )
        # Enforce column names
        # Enforce X_train columns to be string
        X.columns = X.columns.astype(str)

        X.reset_index(drop=True, inplace=True)

        if y is None:
            return X

        # Check if y is np.ndarray, transform to pd.Series
        if isinstance(y, np.ndarray):
            y = check_array(
                y,
                ensure_2d=False,
                dtype="str" if PreprocessingUtils.is_categorical(y) else "numeric",
            )
            y = pd.Series(np.array(y), name="target")
        # if pd.DataFrame, slice first column
        elif isinstance(y, pd.DataFrame):
            y = np.array(y.iloc[:, 0])
            y = check_array(y, ensure_2d=False)
            y = pd.Series(np.array(y), name="target")

        if sample_weight is not None:
            if isinstance(sample_weight, np.ndarray):
                sample_weight = check_array(sample_weight, ensure_2d=False)
                sample_weight = pd.Series(np.array(sample_weight), name="sample_weight")
            elif isinstance(sample_weight, pd.DataFrame):
                sample_weight = np.array(sample_weight.iloc[:, 0])
                sample_weight = check_array(sample_weight, ensure_2d=False)
                sample_weight = pd.Series(np.array(sample_weight), name="sample_weight")

        if sensitive_features is not None:
            if isinstance(sensitive_features, np.ndarray):
                sensitive_features = check_array(sensitive_features, ensure_2d=False)
                sensitive_features = pd.DataFrame(
                    sensitive_features,
                    columns=[
                        "sensitive_" + str(i)
                        for i in range(1, len(sensitive_features[0]) + 1)
                    ],
                )
            elif isinstance(sensitive_features, pd.Series):
                sensitive_features = pd.DataFrame(sensitive_features)

        X, y, sample_weight, sensitive_features = ExcludeRowsMissingTarget.transform(
            X, y, sample_weight, sensitive_features, warn=True
        )

        X.reset_index(drop=True, inplace=True)
        y.reset_index(drop=True, inplace=True)

        if sample_weight is not None:
            sample_weight.reset_index(drop=True, inplace=True)

        if sensitive_features is not None:
            sensitive_features.reset_index(drop=True, inplace=True)

            for col in sensitive_features.columns:
                if pd.api.types.is_numeric_dtype(sensitive_features[col].dtype):
                    self.verbose_print("Sensitive features should be categorical")
                    self.verbose_print(
                        f"Apply automatic binarization for feature {col}"
                    )
                    sensitive_features[col] = pd.DataFrame(
                        pd.qcut(sensitive_features[col], q=2).astype(str)
                    )
                    self.verbose_print(
                        f"New values {list(sensitive_features[col].unique())} for feature {col} are applied"
                    )

        return X, y, sample_weight, sensitive_features

    def _apply_constraints(self):
        if "Linear" in self._algorithms and not (
            self.n_rows_in_ < 10000 and self.n_features_in_ < 1000
        ):
            self._algorithms.remove("Linear")
            self.verbose_print("Linear algorithm was disabled.")

        # remove algorithms in the case of multiclass
        # and too many classes and columns
        if self._ml_task == MULTICLASS_CLASSIFICATION:
            if self.n_classes >= 10 and self.n_features_in_ * self.n_classes > 500:
                if self.algorithms == "auto":
                    for a in ["CatBoost"]:
                        if a in self._algorithms:
                            self._algorithms.remove(a)

            if self.n_features_in_ * self.n_classes > 1000:
                if self.algorithms == "auto":
                    for a in ["Xgboost", "CatBoost"]:
                        if a in self._algorithms:
                            self._algorithms.remove(a)
                if (self.validation_strategy == "auto"
                        and not self._validation_strategy.get("nested_cv")
                        and not (self._auto_cv_policy or {}).get("fixed_folds")):
                    self._validation_strategy = {
                        "validation_type": "split",
                        "train_ratio": 0.9,
                        "shuffle": True,
                    }
                    if self._get_ml_task() != REGRESSION:
                        self._validation_strategy["stratify"] = True

            if self.n_features_in_ * self.n_classes > 10000:
                if self.algorithms == "auto":
                    for a in ["Random Forest", "Extra Trees"]:
                        if a in self._algorithms:
                            self._algorithms.remove(a)

        # Adjust the validation type based on speed of Decision Tree learning
        if (
            self._get_mode() == "Compete"
            and self._total_time_limit is not None
            and self.validation_strategy == "auto"
            and not self._validation_strategy.get("nested_cv")
            and not (self._auto_cv_policy or {}).get("fixed_folds")
            and self._validation_strategy["validation_type"]
            != "split"  # split is the fastest validation type, no need to change
        ):
            # the validation will be adjusted after first Decision Tree learning on
            # train/test split (1-fold)
            self._adjust_validation = True
            self._validation_strategy = self._fastest_validation()

    def _fastest_validation(self):
        strategy = {"validation_type": "split", "train_ratio": 0.9, "shuffle": True}
        if self._get_ml_task() != REGRESSION:
            strategy["stratify"] = True
        return strategy

    def _configure_auto_cv(self, y, sensitive_features=None):
        """Cap automatic CV using original, cleaned, unweighted training counts."""
        self._auto_cv_policy = None
        if self.validation_strategy == "auto" and sensitive_features is not None:
            rows = int(len(y))
            smallest_class = None
            if self._ml_task in (BINARY_CLASSIFICATION, MULTICLASS_CLASSIFICATION):
                counts = y.value_counts()
                smallest_class = int(counts[counts > 0].min())
            folds = min(8, rows, smallest_class if smallest_class is not None else rows)
            if folds < 2:
                raise AutoMLException("Fairness CV needs at least two rows per class and two training rows.")
            self._auto_cv_policy = {
                "max_folds": folds, "repeats": 1, "fixed_folds": True,
                "fairness_cv": True, "small_data": rows < 5000,
                "training_rows": rows, "smallest_class_count": smallest_class,
                "reason": "ordinary 8-fold CV for fairness"
                          + ("; folds limited by row/class counts" if folds < 8 else ""),
            }
            return
        if self.validation_strategy != "auto" or self._mode not in (
            "Perform", "Compete", "Optuna"
        ):
            return
        rows = int(len(y))
        smallest_class = None
        reasons = []
        if rows < 5000:
            reasons.append("fewer than 5000 training rows")
        if self._ml_task in (BINARY_CLASSIFICATION, MULTICLASS_CLASSIFICATION):
            counts = y.value_counts()
            counts = counts[counts > 0]
            smallest_class = int(counts.min())
            if smallest_class < 250:
                reasons.append("smallest class has fewer than 250 samples")
        max_folds = 8 if self._mode == "Compete" or reasons else 10
        if smallest_class is not None and 2 <= smallest_class < max_folds:
            max_folds = smallest_class
            reasons.append("folds limited by the smallest class count")
        self._auto_cv_policy = {
            "max_folds": max_folds,
            "repeats": 1,
            "small_data": bool(reasons),
            "training_rows": rows,
            "smallest_class_count": smallest_class,
            "reason": "; ".join(reasons) if reasons else "sufficient rows and class counts for 10 folds",
        }
        if self._mode == "Compete":
            self._auto_cv_policy.update(
                fixed_folds=True,
                reason=("nested validation below 20000 training rows" if rows < 20000
                        else "ordinary 8-fold CV from 20000 training rows")
                       + ("; folds limited by the smallest class count"
                          if smallest_class is not None and smallest_class < 8 else ""),
            )
        from supervised.nested_validation import automatic_policy
        nested = automatic_policy(self._mode, rows, self._ml_task, smallest_class)
        if nested is not None:
            self._auto_cv_policy.update(max_folds=nested['outer_folds'], repeats=1,
                                        small_data=True, nested_cv=nested)
        logger.debug(
            f"Automatic CV: at most {self._auto_cv_policy['max_folds']} folds "
            f"({self._auto_cv_policy['reason']}); "
            + ("fold counts are fixed for this run."
               if self._auto_cv_policy.get('fixed_folds')
               else "time budget may reduce validation.")
        )

    def _apply_auto_cv_repeats(self, strategy):
        if (self.validation_strategy == "auto"
                and self._auto_cv_policy is not None
                and strategy.get("validation_type") == "kfold"
                and strategy.get("k_folds") == self._auto_cv_policy["max_folds"]):
            if self._auto_cv_policy["repeats"] > 1:
                strategy["repeats"] = self._auto_cv_policy["repeats"]
            strategy.setdefault("random_seed", 1906)

    def _set_adjusted_validation(self):
        if self._validation_strategy["validation_type"] != "split":
            return
        train_time = self._models[-1].get_train_time()
        # the time of Decision Tree training multiply by 5.0
        # to get the rough estimation how much time is needed for
        # other algorithms
        one_fold_time = train_time * 5.0
        # it will be good to train at least 10 models
        min_model_cnt = 10.0
        # the number of folds we can afford during the training
        folds_cnt = np.round(self._total_time_limit / one_fold_time / min_model_cnt)

        # adjust the validation if possible
        if folds_cnt >= 5.0:
            logger.debug(f"Adjust validation. Remove: {self._model_subpaths[0]}")
            k_folds = 5
            if folds_cnt >= 15:
                k_folds = 10
            if self._auto_cv_policy is not None:
                self._auto_cv_policy["time_budget_folds"] = k_folds
                k_folds = min(k_folds, self._auto_cv_policy["max_folds"])
            self._validation_strategy["validation_type"] = "kfold"
            del self._validation_strategy["train_ratio"]
            self._validation_strategy["k_folds"] = k_folds
            self._apply_auto_cv_repeats(self._validation_strategy)
            self.tuner._validation_strategy = self._validation_strategy
            shutil.rmtree(
                os.path.join(self._results_path, self._model_subpaths[0]),
                ignore_errors=True,
            )
            del self._models[0]
            del self._model_subpaths[0]
            del self.tuner._unique_params_keys[0]
            self._adjust_validation = False
            self._apply_constraints_stack_models()
            self.select_and_save_best()  # save validation strategy and its constraints
        else:
            # cant stack models for train/test split
            self._stack_models = False

            self._apply_constraints_stack_models()

    def _apply_class_balance_stacking_constraint(self, y):
        """Avoid stacking when a classification target has a class below 15%."""
        if not self._stack_models or self._ml_task not in (
            BINARY_CLASSIFICATION, MULTICLASS_CLASSIFICATION
        ):
            return
        counts = y.value_counts()
        counts = counts[counts > 0]  # Ignore unused pandas categorical levels.
        minority_count = int(counts.min())
        total = int(counts.sum())
        if minority_count * 100 < total * 15:
            self._stack_models = False
            self._stacking_disabled_reason = "smallest class has fewer than 15% of training rows"
            logger.debug(
                "Disable stacking: smallest class has "
                f"{minority_count}/{total} training rows "
                f"({minority_count / total:.2%}), below 15%."
            )

    def _apply_constraints_stack_models(self):
        if self._validation_strategy["validation_type"] == "split":
            self._stacking_disabled_reason = "holdout validation"
            self._stack_models = False
            self._boost_on_errors = False
        if (self.validation_strategy == "auto" and self._auto_cv_policy is not None
                and self._auto_cv_policy.get("small_data", self._auto_cv_policy["max_folds"] == 5)):
            self._stacking_disabled_reason = "small dataset"
            self._stack_models = False
            self._boost_on_errors = False
        elif "repeats" in self._validation_strategy:
            if (self.validation_strategy == "auto" and self._auto_cv_policy is not None
                    and self._auto_cv_policy["max_folds"] == 5
                    and self._validation_strategy.get("repeats") == self._auto_cv_policy["repeats"]):
                self._stacking_disabled_reason = "small dataset; repeated CV"
            else:
                self._stacking_disabled_reason = "repeated validation"
            self._stack_models = False
            self._boost_on_errors = False

        # update Tuner
        if self.tuner is not None:
            self.tuner._stack_models = self._stack_models
            self.tuner._boost_on_errors = self._boost_on_errors

        # update Time Controler
        if self._time_ctrl is not None:
            self._time_ctrl._is_stacking = self._stack_models

            if "stack" in self._time_ctrl._steps and not self._stack_models:
                self._time_ctrl._steps.remove("stack")
            if (
                "boost_on_errors" in self._time_ctrl._steps
                and not self._boost_on_errors
            ):
                self._time_ctrl._steps.remove("boost_on_errors")

    def _fit(self, X, y, sample_weight=None, cv=None, sensitive_features=None):
        self._verbose = self._get_verbose()
        self._stacking_disabled_reason = None
        self.verbose_print(
            "   ______________\n"
            "  [______________]\n"
            "  /              \\      mljar automl\n"
            " |     mljar      |     Automated Machine Learning\n"
            f" |     automl     |     v{__version__}\n"
            "  \\______________/\n"
        )
        native_compatibility.require_compatible(context="AutoML training")
        if self._training_store is not None:
            raise AutoMLException("This AutoML instance already has an active fit")
        store = Store()
        self._training_store = store
        try:
            return self._fit_with_store(X, y, sample_weight, cv, sensitive_features)
        finally:
            store.clear()
            self._training_store = None

    def _fit_with_store(
        self, X, y, sample_weight=None, cv=None, sensitive_features=None
    ):
        """Fits the AutoML model with data"""
        if self._fit_level == "finished":
            print(
                "This model has already been fitted. You can use predict methods or select a new 'results_path' for a new a 'fit()'."
            )
            return
        # Validate input and build dataframes
        X, y, sample_weight, sensitive_features = self._build_dataframe(
            X, y, sample_weight, sensitive_features
        )

        self.n_rows_in_ = X.shape[0]
        self.n_features_in_ = X.shape[1]
        self.n_classes = len(np.unique(y[~pd.isnull(y)]))

        # Get attributes (__init__ params)
        self._mode = self._get_mode()
        self._ml_task = self._get_ml_task()
        self._results_path = self._get_results_path()
        # RC15 uses every eligible candidate. Saved runs retain their policy.
        if (not os.path.exists(os.path.join(self._results_path, "params.json"))
                and not os.path.exists(os.path.join(self._results_path, "progress.json"))):
            self._ensemble_family_policy = None
        self._total_time_limit = self._get_total_time_limit()
        self._model_time_limit = self._get_model_time_limit()
        from supervised.algorithms.realmlp import check_dependencies
        from supervised.tuner.custom_parameters import validate_custom_params

        validate_custom_params(self.custom_params, self._ml_task)
        if self._mode == "Optuna" and any((self.custom_params or {}).values()):
            raise ValueError(
                "custom_params currently supports random search and hill climbing, "
                "not Optuna mode."
            )
        self._algorithms = self._get_algorithms(sample_weight=sample_weight)
        for algorithm in ["RealMLP", "TabM", "Kumo", "TabICLv2"]:
            if algorithm not in self._algorithms:
                continue
            if algorithm in ["Kumo", "TabICLv2"]:
                from supervised.algorithms.sdm import check_dependencies as check_sdm

                check_sdm()
            elif algorithm == "TabM":
                from supervised.algorithms.tabm import check_dependencies as check_tabm

                check_tabm()
            else:
                check_dependencies()
        if (sensitive_features is not None and isinstance(self.validation_strategy, dict)
                and self.validation_strategy.get("nested_cv")):
            raise AutoMLException(
                "Fairness does not support nested validation. Use validation_strategy='auto' "
                "for ordinary 8-fold CV, or provide an explicit non-nested validation strategy."
            )
        self._configure_auto_cv(y, sensitive_features=sensitive_features)
        self._train_ensemble = self._get_train_ensemble()
        self._stack_models = self._get_stack_models()
        self._eval_metric = self._get_eval_metric()
        self._validation_strategy = self._get_validation_strategy()
        self._verbose = self._get_verbose()
        self._explain_level = self._get_explain_level()
        self._golden_features = self._get_golden_features()
        self._feature_discovery = self._get_feature_discovery()
        self._features_selection = self._get_features_selection()
        self._start_random_models = self._get_start_random_models()
        self._hill_climbing_steps = self._get_hill_climbing_steps()
        self._top_models_to_improve = self._get_top_models_to_improve()
        self._boost_on_errors = self._get_boost_on_errors()
        self._kmeans_features = self._get_kmeans_features()
        self._mix_encoding = self._get_mix_encoding()
        self._max_single_prediction_time = self._get_max_single_prediction_time()
        self._optuna_time_budget = self._get_optuna_time_budget()
        self._optuna_init_params = self._get_optuna_init_params()
        self._optuna_verbose = self._get_optuna_verbose()
        self._n_jobs = self._get_n_jobs()
        self._random_state = self._get_random_state()

        if self._validation_strategy.get("nested_cv"):
            # Target-adaptive feature searches need their own nested search;
            # RC15 starts with original features and fold-fitted preprocessing.
            self._stack_models = False
            if self._validation_strategy['nested_cv'].get('shared_feature_policy') != 'first_inner_v1':
                if self._mode != 'Compete':
                    self._golden_features = False
                self._features_selection = False
            self._feature_discovery = False
            self._boost_on_errors = False
            self._kmeans_features = False
            self.verbose_print("Nested validation: inner CV scores candidates; outer predictions select the ensemble. "
                               "Stacking is disabled.")
            if self._features_selection:
                self.verbose_print("Feature selection shares the first sampled inner split across outer folds.")

        if self._mode == 'Compete' and self._golden_features:
            self.verbose_print("Golden Features: five-fold discovery on all training rows; only 5/5 matches "
                               "are tried on non-TFM models. Shared label-informed discovery affects validation independence.")

        if sensitive_features is not None:
            self._fairness_metric = self._get_fairness_metric()
            self._fairness_threshold = self._get_fairness_threshold()
            self._privileged_groups = self._get_privileged_groups()
            self._underprivileged_groups = self._get_underprivileged_groups()

        self._apply_class_balance_stacking_constraint(y)
        self._adjust_validation = False
        self._apply_constraints()
        if not self._adjust_validation:
            # if there is no validation adjustement
            # then we can apply stack_models constraints immediately
            # if there is validation adjustement
            # then we will apply contraints after the adjustement
            self._apply_constraints_stack_models()

        try:
            self.load_progress()
            if self._fit_level == "finished":
                print(
                    "This model has already been fitted. You can use predict methods or select a new 'results_path' for a new 'fit()'."
                )
                return
            self._check_can_load()

            if self._algorithm_early_stopping is None:
                self._algorithm_early_stopping = AlgorithmEarlyStopping(
                    self._eval_metric,
                    enabled=(self._mode == "Compete" and self._fairness_metric is None
                             and self._optuna_time_budget is None),
                )

            console = TrainingConsole(self)
            console.start()
            logger.debug(AUTOMATION_CONSOLE_TEXT)

            preparation_started = time.time()
            self._start_time = preparation_started
            if self._time_ctrl is not None:
                self._start_time = self._time_ctrl._start_time

            # Automatic Exloratory Data Analysis
            # I disabled EDA, because it won't be supported
            # I recomend use pandas_profiling or Sweetviz
            # if self._explain_level == 2:
            #     EDA.compute(X, y, os.path.join(self._results_path, "EDA"))

            # Save data

            self._save_data(
                X.copy(deep=False),
                y.copy(deep=False),
                None if sample_weight is None else sample_weight.copy(deep=False),
                cv,
                None
                if sensitive_features is None
                else sensitive_features.copy(deep=False),
            )

            tuner = MljarTuner(
                self._get_tuner_params(
                    self._start_random_models,
                    self._hill_climbing_steps,
                    self._top_models_to_improve,
                ),
                self._algorithms,
                self._ml_task,
                self._eval_metric,
                self._validation_strategy,
                self._explain_level,
                self._data_info,
                self._golden_features,
                self._features_selection,
                self._train_ensemble,
                self._stack_models,
                self._adjust_validation,
                self._boost_on_errors,
                self._kmeans_features,
                self._mix_encoding,
                self._optuna_time_budget,
                self._optuna_init_params,
                self._optuna_verbose,
                self._n_jobs,
                self._random_state,
                self._fairness_metric,
                self._fairness_threshold,
                self._privileged_groups,
                self._underprivileged_groups,
                data_store=self._training_store,
                custom_params=self.custom_params,
                feature_discovery=self._feature_discovery,
            )
            self.tuner = tuner
            tuner._algorithm_early_stopping = self._algorithm_early_stopping

            steps = tuner.steps()
            if self._time_ctrl is None:
                self._time_ctrl = TimeController(
                    self._start_time,
                    self._total_time_limit,
                    self._model_time_limit,
                    steps,
                    self._algorithms,
                )

            self._time_ctrl.log_time(
                "prepare_data",
                "prepare_data",
                "prepare_data",
                time.time() - preparation_started,
            )

            for step in steps:
                self._fit_level = step
                start = time.time()
                # self._time_start[step] = start

                if step in ["stack", "ensemble_stacked"] and not self._stack_models:
                    continue

                if step == "adjust_validation":
                    self.verbose_print("\nChoosing validation automatically...")
                else:
                    if console.steps is None:
                        console.plan(steps)
                    console.stage(step)

                if step == "stack":
                    self.prepare_for_stacking()
                if "hill_climbing" in step or step in ["ensemble", "stack"]:
                    if len(self._models) == 0:
                        raise AutoMLException(self._no_models_message())

                generated_params = []
                reused_stage = step in self._all_params
                if reused_stage:
                    generated_params = self._all_params[step]
                elif step == 'golden_features' and self._mode == 'Compete':
                    from supervised.preprocessing.goldenfeatures_recurrence import prepare_stage
                    generated_params = prepare_stage(self, tuner)
                elif (self._validation_strategy.get('nested_cv', {}).get('shared_feature_policy') == 'first_inner_v1'
                      and step in ('golden_features', 'insert_random_feature', 'features_selection')):
                    from supervised.nested_features import prepare_stage
                    generated_params = prepare_stage(self, tuner, step)
                elif step == "feature_discovery":
                    generated_params = self._prepare_feature_discovery()
                    # Persist the snapshot of parents and profiles before the first trial.
                    self.save_progress(step, generated_params)
                else:
                    generated_params = tuner.generate_params(
                        step,
                        self._models,
                        self._results_path,
                        self._stacked_models,
                        self._total_time_limit,
                    )

                self._report_algorithm_early_stopping()
                if generated_params is not None:
                    self.save_progress(step, generated_params)
                if generated_params is None or not generated_params:
                    if (step == 'insert_random_feature'
                            and self._validation_strategy.get('nested_cv', {}).get('shared_feature_policy') == 'first_inner_v1'
                            and os.path.exists(os.path.join(self._results_path, 'shared_nested_features', 'selection.json'))):
                        self.verbose_print('  Shared feature selection saved; selected-feature candidates follow.')
                        continue
                    if step == 'golden_features' and self._mode == 'Compete':
                        status_path = os.path.join(self._results_path, 'golden_features_recurrence', 'stage-status.json')
                        if os.path.exists(status_path):
                            with open(status_path) as fin:
                                stage_status = json.load(fin)
                            if stage_status.get('status') == 'skipped':
                                if reused_stage:
                                    self.verbose_print(f"  Golden Features: {stage_status['message']}")
                                continue
                    if "_update_" not in step:
                        self.verbose_print(
                            f"  Skipped {step_label(step).lower()}: no new candidates."
                        )
                    continue
                if generated_params:
                    if not self._time_ctrl.enough_time_for_step(self._fit_level):
                        self.verbose_print(f"  Skipped {step_label(step).lower()}: time limit reached.")
                        continue
                    else:
                        pending_count = sum(p.get("status") not in ("trained", "skipped", "error", "not_trained", "not_started")
                                            for p in generated_params)
                        model_str = "models" if pending_count != 1 else "model"
                        if step != "adjust_validation":
                            self.verbose_print(f"  Up to {pending_count} {model_str} to check.")

                allowance_skips = 0
                for params in generated_params:
                    if params.get("status", "") in ["trained", "skipped", "error", "not_trained", "not_started"]:
                        if params.get("budget_skip", {}).get("reason_code") == "exploration_allowance_exhausted":
                            allowance_skips += 1
                        elif "algorithm_early_stopping" not in params:
                            self.verbose_print(f"{params['name']}: {params['status']}.")
                        continue

                    from supervised.tuner.sdm_search import fallback_skip
                    size_skip = fallback_skip(params, self._all_params)
                    if size_skip:
                        params.update(status="skipped", final_loss=None, train_time=None,
                                      sdm_search_skip=size_skip)
                        self.save_progress(step, generated_params)
                        continue
                    policy = self._algorithm_early_stopping
                    if policy.skip_candidate(step, params):
                        self._report_algorithm_early_stopping()
                        self.save_progress(step, generated_params)
                        continue
                    if policy.enabled and not policy.tuning_step(step):
                        self._time_ctrl.set_active_algorithms(step, {
                            p["learner"]["model_type"] for p in generated_params
                            if "learner" in p
                        })
                    if policy.enabled and policy.tuning_step(step):
                        self._time_ctrl.set_active_algorithms(step, {
                            p["learner"]["model_type"] for p in generated_params
                            if p.get("status") not in ("trained", "skipped", "error", "not_trained", "not_started")
                            and policy.decision(step, p) is None
                        })

                    attempt_start = time.monotonic()
                    configuration = self._trial_configuration(params) if "learner" in params else None
                    outcome = "skipped"
                    try:
                        trained = False
                        if "ensemble" in step:
                            trained = self.ensemble_step(
                                is_stacked=params["is_stacked"]
                            )
                        else:
                            self._resource_preflight(params)
                            trained = self.train_model(params)
                        params["status"] = "trained" if trained else "skipped"
                        outcome = params["status"]
                        params["final_loss"] = self._models[-1].get_final_loss() if trained else None
                        params["train_time"] = self._models[-1].get_train_time() if trained else None
                        if trained:
                            policy.observe(step, params, params["final_loss"])

                        if (
                            self._adjust_validation
                            and len(self._models) == 1
                            and step == "adjust_validation"
                        ):
                            self._set_adjusted_validation()

                    except BudgetExceededError as e:
                        outcome = "budget_exhausted"
                        started = e.details.get("phase") not in (
                            "admission", "pilot_admission", "stacking_admission")
                        params.update(status="not_trained" if started else "not_started",
                                      final_loss=None, train_time=None)
                        params["budget_skip"] = {
                            "reason": str(e), "elapsed": time.monotonic() - attempt_start,
                            "allowance": params.get("candidate_time_limit"), **e.details,
                        }
                        if e.details.get("reason_code") == "exploration_allowance_exhausted":
                            allowance_skips += 1
                        else:
                            self.verbose_print(f"Skip {params.get('name')}: {e}")
                    except CandidateValidationError as e:
                        params.update(status="skipped", final_loss=None, train_time=None)
                        params["candidate_skip"] = dict(
                            message=str(e), **e.details,
                            learner=deepcopy(params.get("learner", {})),
                        )
                        self.verbose_print(f"Skip {params.get('name')}: {e}")
                    except ResourceAdmissionError as e:
                        params["status"] = "skipped"
                        params["resource_skip"] = dict(
                            reason=str(e), resources=e.resources,
                            learner=deepcopy(params.get("learner", {})),
                        )
                    except NotTrainedException as e:
                        outcome = "error"
                        params["status"] = "error"
                        self.verbose_print(
                            params.get("name") + " not trained. " + str(e)
                        )
                    except NativeCompatibilityError:
                        raise
                    except Exception as e:
                        outcome = "error"
                        import traceback

                        self._update_errors_report(
                            params.get("name"), str(e) + "\n" + traceback.format_exc()
                        )
                        params["status"] = "error"

                    finally:
                        if "learner" in params:
                            self._time_ctrl.record_attempt(
                                params["name"], params["learner"]["model_type"], step,
                                time.monotonic() - attempt_start, outcome, configuration,
                                params.get("budget_skip"),
                            )

                    self.save_progress(step, generated_params)

                if allowance_skips:
                    noun = "candidate" if allowance_skips == 1 else "candidates"
                    self.verbose_print(
                        f"  {step_label(step)}: skipped {allowance_skips} {noun} "
                        "because the remaining time budget was too small."
                    )

            if not self._models:
                raise AutoMLException(self._no_models_message())
            self._fit_level = "finished"
            self.save_progress()
            self.select_and_save_best(show_warnings=True)
            if self._budget_skip_records():
                self.verbose_print(
                    f"Stopped or skipped {len(self._budget_skip_records())} candidates within "
                    "time budgets. Details: budget_skips.json"
                )
            if self._resource_skip_records():
                self.verbose_print(
                    f"Skipped {len(self._resource_skip_records())} candidates exceeding "
                    "resource budgets. Details: resource_skips.json"
                )
            if self._candidate_skip_records():
                self.verbose_print(
                    f"Skipped {len(self._candidate_skip_records())} unusable candidates. "
                    "Details: candidate_skips.json"
                )

            # Training encodings support interrupted searches, not inference.
            discovery_root = os.path.join(self._results_path, "feature_discovery")
            if os.path.isdir(discovery_root):
                for directory in os.scandir(discovery_root):
                    cache = os.path.join(directory.path, "training.joblib")
                    if directory.is_dir() and os.path.isfile(cache):
                        os.remove(cache)

            console.finish(time.time() - self._start_time)

            if self._fairness_metric is not None:
                # check if we have fair model
                has_fair_model = False
                for m in self._models:
                    if m.is_fair():
                        has_fair_model = True
                        break
                if not has_fair_model:
                    self.verbose_print(
                        "AutoML can't construct model that meets your fairness criteria."
                    )
                    self.verbose_print("What you can do?")
                    self.verbose_print(
                        "1. Please include more samples that are not biased."
                    )
                    self.verbose_print(
                        "2. Please examine the most unfairly treated samples."
                    )
                    self.verbose_print("3. Please change fairness threshold.")

        except Exception as e:
            raise e

        return self

    def _update_errors_report(self, model_name, error_msg):
        """Append error message to errors.md file."""
        errors_filename = os.path.join(self._get_results_path(), "errors.md")
        with open(errors_filename, "a") as fout:
            self.verbose_print(f"There was an error during {model_name} training.")
            self.verbose_print(f"Please check {errors_filename} for details.")
            fout.write(f"## Error for {model_name}\n\n")
            fout.write(error_msg)
            link = "https://github.com/mljar/mljar-supervised/issues/new"
            fout.write(
                f"\n\nPlease set a GitHub issue with above error message at: {link}"
            )
            fout.write("\n\n")

    def _final_selection_loss(self, model):
        # Once a pooled ensemble exists, compare individual models on exactly
        # the same score, never their inner or mean-fold losses.
        if any(isinstance(m, Ensemble) and m.validation_score_aggregation == 'pooled_oof'
               for m in self._models):
            if isinstance(model, Ensemble):
                if model.validation_score_aggregation == 'pooled_oof':
                    return model.get_final_loss()
            frame = model.get_out_of_folds()
            return Metric({'name': self._eval_metric})(
                frame[[c for c in frame if 'target' in c]],
                frame[[c for c in frame if 'prediction' in c]], frame.get('sample_weight'))
        return model.get_selection_loss() if hasattr(model, 'get_selection_loss') else model.get_final_loss()

    def select_and_save_best(self, show_warnings=False):
        # Select best model based on the lowest loss
        self._best_model = None

        if self._models:
            if self._fairness_metric is not None:
                models = [
                    m
                    for m in self._models
                    if m.is_valid()
                    # and m.is_fast_enough(self._max_single_prediction_time)
                    and m.is_fair()
                ]

                if models:
                    # if there are fair models, we select the one with best performance
                    self._best_model = min(
                        models,
                        key=self._final_selection_loss,
                    )
                else:
                    # if no models are fair, we select the most fair model
                    if "ratio" in self._fairness_metric.lower():
                        self._best_model = max(
                            [m for m in self._models if m.is_valid()],
                            key=lambda x: x.get_best_fairness(),
                        )
                    else:
                        self._best_model = min(
                            [m for m in self._models if m.is_valid()],
                            key=lambda x: x.get_best_fairness(),
                        )

            else:
                model_list = [
                    m
                    for m in self._models
                    if m.is_valid()
                    and m.is_fast_enough(self._max_single_prediction_time)
                ]
                if model_list:
                    self._best_model = min(
                        model_list,
                        key=self._final_selection_loss,
                    )
        # if none selected please select again and warn the user
        if (
            len(self._models)
            and self._best_model is None
            and self._max_single_prediction_time is not None
        ):
            if show_warnings:
                msg = (
                    "*" * 64
                    + "\nThere were no model with prediction time smaller than the limit.\n"
                    + "Please increase the prediction time for single sample,\n"
                    + "or please to use train/test split for validation\n"
                    + "*" * 64
                )
                self.verbose_print(msg)

            self._best_model = min(
                [m for m in self._models if m.is_valid()],
                key=self._final_selection_loss,
            )

        with open(os.path.join(self._results_path, "params.json"), "w") as fout:
            params = {
                "mode": self._mode,
                "ml_task": self._ml_task,
                "results_path": self._results_path,
                "total_time_limit": self._total_time_limit,
                "model_time_limit": self._model_time_limit,
                "algorithms": self._algorithms,
                "requested_algorithms": getattr(self, "_requested_algorithms", self.algorithms),
                "native_compatibility": self._native_compatibility,
                "custom_params": self.custom_params,
                "train_ensemble": self._train_ensemble,
                "stack_models": self._stack_models,
                "eval_metric": self._eval_metric,
                "validation_strategy": self._validation_strategy,
                "auto_cv_policy": self._auto_cv_policy,
                "ensemble_family_policy": self._ensemble_family_policy,
                "verbose": self._verbose,
                "explain_level": self._explain_level,
                "golden_features": self._golden_features,
                "feature_discovery": self._feature_discovery,
                "features_selection": self._features_selection,
                "start_random_models": self._start_random_models,
                "hill_climbing_steps": self._hill_climbing_steps,
                "top_models_to_improve": self._top_models_to_improve,
                "boost_on_errors": self._boost_on_errors,
                "kmeans_features": self._kmeans_features,
                "mix_encoding": self._mix_encoding,
                "max_single_prediction_time": self._max_single_prediction_time,
                "n_jobs": self._n_jobs,
                "random_state": self._random_state,
                "saved": self._model_subpaths,
                "fit_level": self._fit_level,
            }
            if self._best_model is not None:
                params["best_model"] = self._best_model.get_name()
                load_on_predict = []
                load_on_predict += self._best_model.involved_model_names()
                if self._best_model._is_stacked and self._stacked_models is not None:
                    for m in self._stacked_models:
                        load_on_predict += m.involved_model_names()
                params["load_on_predict"] = list(np.unique(load_on_predict))

            if self._stacked_models is not None:
                params["stacked"] = [m.get_name() for m in self._stacked_models]
            fout.write(json.dumps(params, indent=4, cls=MLJSONEncoder))

        if getattr(self, "_native_diagnostic", ""):
            with open(os.path.join(self._results_path, "native_compatibility.log"), "w") as fout:
                fout.write(self._native_diagnostic[:native_compatibility.MAX_OUTPUT_BYTES])

        if self._explain_level == 2:
            from supervised.utils.blueprint import save_blueprints

            try:
                save_blueprints(
                    self._results_path, self._model_subpaths, params
                )
            except (OSError, ValueError, TypeError) as exc:
                warnings.warn(f"Could not generate model blueprints: {exc}", RuntimeWarning)
            # Cached HTML includes inline SVGs; rebuild it after report updates.
            html_path = os.path.join(self._results_path, "README.html")
            if os.path.exists(html_path):
                os.remove(html_path)

        self._save_report()

    def _save_report(self):
        """Refresh report artifacts without changing fitted models or selection."""
        if self._models:
            html_path = os.path.join(self._results_path, "README.html")
            if os.path.exists(html_path):
                os.remove(html_path)
            ldb = self.get_leaderboard(original_metric_values=True, for_report=True)
            ldb.to_csv(os.path.join(self._results_path, "leaderboard.csv"), index=False)

            # save report
            ldb.insert(loc=0, column="Best model", value="")
            ldb.loc[
                ldb.name == self._best_model.get_name(), "Best model"
            ] = "**the best**"
            ldb["name"] = [f"[{m}]({m}/README.md)" for m in ldb["name"].values]

            with open(os.path.join(self._results_path, "README.md"), "w") as fout:
                fout.write(f"# AutoML Leaderboard\n\n")
                if os.path.exists(os.path.join(self._results_path, 'shared_nested_features', 'golden.json')) or os.path.exists(os.path.join(self._results_path, 'shared_nested_features', 'selection.json')):
                    fout.write("Shared feature experiment: Golden Features/selection are learned from the first "
                               "sampled inner split and reused across outer folds. Validation scores are affected "
                               "by this cross-fold feature-selection leakage.\n\n")
                if self._native_compatibility and self._native_compatibility.get("skipped_algorithms"):
                    skipped = ", ".join(self._native_compatibility["skipped_algorithms"])
                    reason = self._native_compatibility["reason"]
                    fout.write(
                        f"Native runtime compatibility: skipped **{skipped}** "
                        f"({reason}). Training used the remaining algorithms.\n\n"
                    )
                fout.write(tabulate(ldb.values, ldb.columns, tablefmt="pipe"))
                fout.write(f"\n\n> {AUTOMATION_DISCLOSURE_TEXT}\n\n")
                policy = self._algorithm_early_stopping
                if policy is not None and policy.enabled and policy.paused:
                    fout.write(
                        "\n\n## Algorithm early stopping\n\n"
                        f"Skipped {len(policy.skipped)} candidates while tuning original features. "
                        "After at least three distinct successful configurations, an algorithm "
                        "must retain 80% of the leader's improvement over the fixed initial reference. "
                        "Trained models remain eligible for ensembles and stacking. "
                        "[Decisions and validation scores](algorithm_early_stopping.json).\n"
                    )
                skips = self._resource_skip_records()
                if skips:
                    fout.write(
                        f"\n\n## Resource budgets\n\n{len(skips)} candidates were skipped "
                        "before model allocation because their estimated requirements "
                        "exceeded the available budget. "
                        "[Configurations and memory estimates](resource_skips.json).\n"
                    )
                skipped_weights = getattr(
                    getattr(self, "tuner", None), "_weight_skip_reported", set()
                )
                if skipped_weights:
                    fout.write(
                        "\n\nSample-weighted training was skipped for: "
                        + ", ".join(sorted(skipped_weights))
                        + ". These algorithms do not support sample weights.\n"
                    )
                if self._fairness_metric is not None and self._best_model is not None:
                    additional_metrics = self._best_model.get_additional_metrics() or {}
                    fairness_metrics = additional_metrics.get("fairness_metrics")
                    certificate_info = FairnessReport.certificate_info(
                        self._best_model.get_name(),
                        self._ml_task,
                        fairness_metrics,
                        self._best_model.get_worst_fairness(),
                        self._best_model.is_fair(),
                    )
                    FairnessReport.write_certificate_section(fout, certificate_info)
                LeaderboardPlots.compute(
                    ldb, self._results_path, fout, self._fairness_threshold
                )

                if self._fit_level == "finished":
                    AutoMLPlots.add(self._results_path, self._models, fout)

                if self._candidate_skip_records():
                    fout.write(
                        "\n\n## Candidate validation\n\n"
                        f"Skipped {len(self._candidate_skip_records())} configurations "
                        "that could not produce a usable fit on a training fold. "
                        "[Reasons and parameters](candidate_skips.json).\n"
                    )
                if self._budget_skip_records():
                    fout.write(
                        "\n\n## Time budgets\n\n"
                        f"Stopped or skipped {len(self._budget_skip_records())} candidates "
                        "within time budgets. These are not training errors. "
                        "[Reasons and timings](budget_skips.json).\n"
                    )

    def get_ensemble_models(self, ensemble_name="Ensemble"):
        try:
            results_path = self._get_results_path()
            with open(os.path.join(results_path, ensemble_name, "ensemble.json")) as file:
                params = json.load(file)
            return [m["model"] for m in params["selected_models"]]
        except Exception as e:
            return []

    def models_needed_on_predict(self, required_model_name):
        results_path = self._get_results_path()
        with open(os.path.join(results_path, "params.json")) as file:
            params = json.load(file)
        saved_models = params.get("saved", [])
        stacked_models = params.get("stacked", [])

        if required_model_name not in saved_models:
            raise AutoMLException(
                f"Can't load model {required_model_name}. Please check if the model's name is correct."
            )
        # single model needed
        if (
            "Stacked" not in required_model_name
            and "Ensemble" not in required_model_name
        ):
            return [required_model_name]
        ensemble_models = self.get_ensemble_models("Ensemble")
        # ensemble of single models
        if required_model_name == "Ensemble":
            return ensemble_models + [required_model_name]
        # single model on stacked data
        if required_model_name != "Stacked_Ensemble":
            return list(
                np.unique(
                    ensemble_models
                    + ["Ensemble"]
                    + stacked_models
                    + [required_model_name]
                )
            )
        # must be stacked ensemble
        stacked_ensemble_models = self.get_ensemble_models("Stacked_Ensemble")
        return list(
            np.unique(
                ensemble_models
                + ["Ensemble"]
                + stacked_models
                + stacked_ensemble_models
                + [required_model_name]
            )
        )

    def _base_predict(self, X, model=None):
        native_compatibility.require_compatible(context="AutoML prediction")
        if model is None:
            if self._best_model is None:
                self.load(self.results_path)
            model = self._best_model

        if model is None:
            raise AutoMLException(
                "This model has not been fitted yet. Please call `fit()` first."
            )

        X = self._build_dataframe(X)
        if not isinstance(X.columns[0], str):
            X.columns = [str(c) for c in X.columns]

        input_columns = X.columns.tolist()
        for column in self._data_info["columns"]:
            if column not in input_columns:
                raise AutoMLException(
                    f"Missing column: {column} in input data. Cannot predict"
                )

        X = X[self._data_info["columns"]]
        self._validate_X_predict(X)

        with PredictionContext() as context:
            if model._is_stacked:
                self._perform_model_stacking()
                X_stacked = self.get_stacked_data(
                    X, mode="predict", prediction_context=context
                )
                if model.get_type() == "Ensemble":
                    # Ensemble uses both original and stacked data.
                    predictions = context.predict(model, X, X_stacked)
                else:
                    predictions = context.predict(model, X_stacked)
            else:
                predictions = context.predict(model, X)
            # Labels/thresholds are applied below, outside the shared cache.
            predictions = predictions.copy()
            if self._max_single_prediction_time is not None:
                model._prediction_time_by_model = dict(context.model_prediction_times)

        if self._ml_task == BINARY_CLASSIFICATION:
            # need to predict the label based on predictions and threshold
            neg_label, pos_label = (
                predictions.columns[0][11:],
                predictions.columns[1][11:],
            )

            if neg_label == "0" and pos_label == "1":
                neg_label, pos_label = 0, 1
            target_is_numeric = self._data_info.get("target_is_numeric", False)
            if target_is_numeric:
                neg_label = int(neg_label)
                pos_label = int(pos_label)
            # assume that it is binary classification
            predictions["label"] = predictions.iloc[:, 1] > model._threshold
            predictions["label"] = predictions["label"].map(
                {True: pos_label, False: neg_label}
            )
            return predictions
        elif self._ml_task == MULTICLASS_CLASSIFICATION:
            target_is_numeric = self._data_info.get("target_is_numeric", False)
            if target_is_numeric:
                try:
                    predictions["label"] = predictions["label"].astype(int)
                except Exception as e:
                    predictions["label"] = predictions["label"].astype(float)
            return predictions
        # Regression
        else:
            return predictions

    def _predict(self, X):
        predictions = self._base_predict(X)
        # Return predictions
        # If classification task the result is in column 'label'
        # If regression task the result is in column 'prediction'
        return (
            predictions["label"].to_numpy()
            if self._ml_task != REGRESSION
            else predictions["prediction"].to_numpy()
        )

    def _predict_proba(self, X):
        # Check is task type is correct
        if self._ml_task == REGRESSION:
            raise AutoMLException(
                f"Method `predict_proba()` can only be used when in classification tasks. Current task: '{self._ml_task}'."
            )

        # Make and return predictions
        # If classification task the result is in column 'label'
        # Need to drop `label` column.
        return self._base_predict(X).drop(["label"], axis=1).to_numpy()

    def _predict_all(self, X):
        # Make and return predictions
        return self._base_predict(X)

    def _score(self, X, y=None, sample_weight=None):
        # y default must be None for scikit-learn compatibility

        # Check if y is None
        if y is None:
            raise AutoMLException("y must be specified.")

        predictions = self._predict(X)
        return (
            r2_score(y, predictions, sample_weight=sample_weight)
            if self._ml_task == REGRESSION
            else accuracy_score(y, predictions, sample_weight=sample_weight)
        )

    def _get_mode(self):
        """Gets the current mode"""
        self._validate_mode()
        return deepcopy(self.mode)

    def _get_ml_task(self):
        """Gets the current ml_task. If "auto" it is determined"""
        self._validate_ml_task()
        if self.ml_task == "auto":
            classes_number = self.n_classes
            if classes_number == 2:
                self._estimator_type = "classifier"  # for sk-learn api
                return BINARY_CLASSIFICATION
            elif classes_number <= 20:
                self._estimator_type = "classifier"  # for sk-learn api
                return MULTICLASS_CLASSIFICATION
            else:
                self._estimator_type = "regressor"  # for sk-learn api
                return REGRESSION
        else:
            return deepcopy(self.ml_task)

    def _get_results_path(self):
        """Gets the current results_path"""
        # if we already have the results path set, please return it
        if self._results_path is not None:
            return self._results_path

        self._validate_results_path()

        path = self.results_path

        if path is None:
            for i in range(1, 10001):
                name = f"AutoML_{i}"
                if not os.path.exists(name):
                    self.create_dir(name)
                    self._results_path = name
                    return name
            # If it got here, could not create, raise expection
            raise AutoMLException("Cannot create directory for AutoML results")
        elif os.path.exists(self.results_path) and (
            os.path.exists(os.path.join(self.results_path, "params.json"))
            or os.path.exists(os.path.join(self.results_path, "progress.json"))
        ):  # Includes interruption before the first model was saved.
            self._results_path = path
            return path
        # Dir does not exist, create it
        elif not os.path.exists(path):
            self.create_dir(path)
            self._results_path = path
            return path
        # Dir exists and is empty, use it
        elif os.path.exists(path) and not len(os.listdir(path)):
            self._results_path = path
            return path
        elif os.path.exists(path) and len(os.listdir(path)):
            raise AutoMLException(
                f"Cannot set directory for AutoML. Directory '{path}' is not empty."
            )

        raise AutoMLException("Cannot set directory for AutoML results")

    def _get_total_time_limit(self):
        """Gets the current total_time_limit"""
        self._validate_total_time_limit()
        if self._get_mode() == "Optuna":
            return None  # there no training limit for model in the Optuna mode
            # just train and be happy with super models :)
        return deepcopy(self.total_time_limit)

    def _get_model_time_limit(self):
        """Gets the current model_time_limit"""
        self._validate_model_time_limit()
        return deepcopy(self.model_time_limit)

    def _get_algorithms(self, sample_weight=None):
        self._requested_algorithms = deepcopy(self.algorithms)
        algorithms = self._candidate_algorithms()
        if sample_weight is not None:
            for algorithm in list(algorithms):
                if algorithm not in native_compatibility.TORCH_ALGORITHMS:
                    continue
                if self.algorithms != "auto":
                    raise ValueError(
                        f"{algorithm} does not support sample weights. "
                        "Remove it from algorithms for weighted training."
                    )
                warnings.warn(f"{algorithm} skipped because sample weights are not supported.")
                algorithms.remove(algorithm)
        native_compatibility.validate_dependencies(algorithms)
        result = native_compatibility.check_native_compatibility(
            any(name in native_compatibility.TORCH_ALGORITHMS for name in algorithms)
        )
        effective = list(algorithms)
        skipped = []
        if not native_compatibility.allowed(result):
            if self.algorithms != "auto" or native_compatibility.torch_loaded():
                native_compatibility.raise_incompatible(result, ", ".join(algorithms))
            skipped = [name for name in algorithms if name in native_compatibility.TORCH_ALGORITHMS]
            effective = [name for name in algorithms if name not in skipped]
            if not effective:
                native_compatibility.raise_incompatible(result, "any eligible algorithm")
        modern_networks = [name for name in ("RealMLP", "TabM") if name in effective]
        if self.algorithms == "auto" and "Neural Network" in effective and modern_networks:
            effective.remove("Neural Network")
            logger.debug(
                "Neural Network skipped in automatic selection because "
                f"{', '.join(modern_networks)} is enabled."
            )
        if result["status"] == "not_needed":
            self._native_compatibility = None
            self._native_diagnostic = ""
            return effective
        evidence = {key: value for key, value in result.items() if key != "diagnostic"}
        evidence.update(requested_algorithms=deepcopy(self.algorithms),
                        effective_algorithms=effective, skipped_algorithms=skipped)
        changed = self._native_compatibility != evidence
        self._native_compatibility = evidence
        self._native_diagnostic = result.get("diagnostic", "")
        if skipped and changed and self.verbose:
            self.verbose_print(
                f"{', '.join(skipped)} skipped: native runtime compatibility "
                f"could not be verified ({result['reason']}). "
                "Training continues with the available standard models."
            )
        return effective

    def _candidate_algorithms(self):
        """Gets the current algorithms. If "auto" it is determined"""
        self._validate_algorithms()
        if self.algorithms == "auto":
            if self._get_mode() == "Explain":
                return [
                    "Baseline",
                    "Linear",
                    "Decision Tree",
                    "Random Forest",
                    "Xgboost",
                    "Neural Network",
                ]
            if self._get_mode() == "Perform":
                return [
                    "Linear",
                    "Random Forest",
                    "LightGBM",
                    "Xgboost",
                    "CatBoost",
                    "Neural Network",
                ]
            if self._get_mode() == "Compete":
                from supervised.algorithms.realmlp import dependencies_available

                algorithms = [
                    "Decision Tree",
                    "Linear",
                    "Random Forest",
                    "Extra Trees",
                    "LightGBM",
                    "Xgboost",
                    "CatBoost",
                    "Neural Network",
                ]
                if dependencies_available():
                    algorithms.append("RealMLP")
                from supervised.algorithms.tabm import (
                    dependencies_available as tabm_available,
                )

                if tabm_available():
                    algorithms.append("TabM")
                from supervised.algorithms.sdm import automatic_available

                if automatic_available():
                    algorithms.extend(["Kumo", "TabICLv2"])
                return algorithms
            if self._get_mode() == "Optuna":
                return [
                    "Random Forest",
                    "Extra Trees",
                    "LightGBM",
                    "Xgboost",
                    "CatBoost",
                    "Neural Network",
                ]
        else:
            if self._get_mode() != "Compete":
                for algorithm in ["RealMLP", "TabM", "Kumo", "TabICLv2"]:
                    if algorithm in self.algorithms:
                        raise ValueError(f'{algorithm} is supported only in mode="Compete".')
            return deepcopy(self.algorithms)

    def _get_train_ensemble(self):
        """Gets the current train_ensemble"""
        self._validate_train_ensemble()
        return deepcopy(self.train_ensemble)

    def _get_stack_models(self):
        """Gets the current stack_models"""
        self._validate_stack_models()
        if self.stack_models == "auto":
            val = self._get_validation_strategy()
            if val.get("validation_type", "") == "custom":
                return False
            return True if self.mode in ["Compete", "Optuna"] else False
        else:
            return deepcopy(self.stack_models)

    def _get_eval_metric(self):
        """Gets the current eval_metric"""
        self._validate_eval_metric()
        if isinstance(self.eval_metric, types.FunctionType):
            UserDefinedEvalMetric().set_metric(self.eval_metric)
            return "user_defined_metric"

        if self.eval_metric == "auto":
            if self._get_ml_task() == BINARY_CLASSIFICATION:
                return "logloss"
            elif self._get_ml_task() == MULTICLASS_CLASSIFICATION:
                return "logloss"
            elif self._get_ml_task() == REGRESSION:
                return "rmse"
        else:
            return deepcopy(self.eval_metric)

    def _get_validation_strategy(self):
        """Gets the current validation_strategy"""
        strat = {}
        self._validate_validation_strategy()
        if self.validation_strategy == "auto":
            if (self._auto_cv_policy or {}).get("fairness_cv"):
                strat = {
                    "validation_type": "kfold",
                    "k_folds": self._auto_cv_policy["max_folds"],
                    "repeats": 1, "shuffle": True, "stratify": True,
                    "random_seed": 1906,
                }
            elif self._get_mode() == "Explain":
                strat = {
                    "validation_type": "split",
                    "train_ratio": 0.75,
                    "shuffle": True,
                    "stratify": True,
                }
            elif self._get_mode() == "Perform":
                strat = {
                    "validation_type": "kfold",
                    "k_folds": 5,
                    "shuffle": True,
                    "stratify": True,
                }
            elif self._get_mode() in ["Compete", "Optuna"]:
                strat = {
                    "validation_type": "kfold",
                    "k_folds": 8 if self._get_mode() == "Compete" else 10,
                    "shuffle": True,
                    "stratify": True,
                }
            if strat.get("validation_type") == "kfold" and self._auto_cv_policy is not None:
                strat["k_folds"] = (self._auto_cv_policy["max_folds"]
                    if self._auto_cv_policy.get("small_data", False)
                    else min(strat["k_folds"], self._auto_cv_policy["max_folds"]))
            self._apply_auto_cv_repeats(strat)
            if self._auto_cv_policy is not None and self._auto_cv_policy.get("nested_cv"):
                strat.update(nested_cv=deepcopy(self._auto_cv_policy["nested_cv"]), repeats=1,
                             random_seed=1906, k_folds=self._auto_cv_policy['nested_cv']['outer_folds'])
            if self._get_ml_task() == REGRESSION:
                if "stratify" in strat:
                    # it's better to always check
                    # before delete (trust me)
                    del strat["stratify"]
            return strat
        else:
            strat = deepcopy(self.validation_strategy)
            if self._get_ml_task() == REGRESSION:
                if "stratify" in strat:
                    del strat["stratify"]
            return strat

    def _get_verbose(self):
        """Gets the current verbose"""
        self._validate_verbose()
        return deepcopy(self.verbose)

    def _get_explain_level(self):
        """Gets the current explain_level"""
        self._validate_explain_level()
        if self.explain_level == "auto":
            if self._get_mode() == "Explain":
                return 2
            if self._get_mode() == "Perform":
                return 1
            if self._get_mode() == "Compete":
                return 0
            if self._get_mode() == "Optuna":
                return 0
        else:
            return deepcopy(self.explain_level)

    def _get_golden_features(self):
        self._validate_golden_features()
        if self.golden_features == "auto":
            return self._get_mode() == 'Compete'
        else:
            return deepcopy(self.golden_features)

    def _get_feature_discovery(self):
        value = self.feature_discovery
        if value != "auto" and not isinstance(value, bool):
            raise ValueError("feature_discovery must be 'auto', True or False")
        if value is False or value == "auto":
            return False
        reason = None
        if not discovery_supports_validation(self._validation_strategy):
            reason = "Feature discovery requires shuffled split or K-fold validation; custom/group/time-ordered encoding is not supported."
        else:
            try:
                check_discovery_dependencies()
            except AutoMLException as exc:
                reason = str(exc)
        if reason:
            raise AutoMLException(reason)
        return True

    def _prepare_feature_discovery(self):
        remaining = self._time_ctrl.remaining_step_time("feature_discovery")
        allocation = self._time_ctrl.time_should_use("feature_discovery")
        if self._total_time_limit is None or self._model_time_limit is not None:
            allocation = self._model_time_limit or 60
        budget = min(allocation, remaining) * 0.25
        if budget <= 0:
            self.verbose_print("Skip feature_discovery: no time remaining in this step.")
            return []
        # Reserve generation time before selecting parents. Filter before taking
        # the top models so faster runners-up can be tried when leaders cannot.
        parents = self.tuner.feature_discovery_parents(
            self._models, max_train_time=remaining - budget
        )
        if not parents:
            self.verbose_print(
                "Skip feature_discovery: no eligible parent fits the remaining training time."
            )
            return []
        self.verbose_print(
            f"* Step feature_discovery: up to 3 feature sets for {len(parents)} parents; discovery budget {budget:.1f}s."
        )
        discovery = FeatureDiscovery(
            self._results_path,
            self._ml_task,
            self._random_state,
            self._n_jobs,
            self._training_store,
        )
        started = time.monotonic()
        prepared, configurations = {}, {}
        groups = {joblib.hash(m.validation_params) for m in parents}
        try:
            for parent in parents:
                key = joblib.hash(parent.validation_params)
                if key not in prepared:
                    available = budget - (time.monotonic() - started)
                    if available <= 0:
                        break
                    try:
                        prepared[key] = discovery.prepare(
                            parent.validation_params,
                            available / (len(groups) - len(prepared)),
                            progress=self.verbose_print,
                        )
                    except Exception:
                        import traceback

                        self._update_errors_report("feature_discovery", traceback.format_exc())
                        prepared[key] = None
                configurations[parent.get_name()] = prepared[key]
        finally:
            self._time_ctrl.log_time(
                "feature_discovery",
                "preprocessing",
                "feature_discovery",
                time.monotonic() - started,
            )
            self.save_progress()
        return self.tuner.get_feature_discovery_params(
            self._models, parents, configurations
        )

    def _get_features_selection(self):
        """Gets the current features_selection"""
        self._validate_features_selection()
        if self.features_selection == "auto":
            return False
        else:
            return deepcopy(self.features_selection)

    def _get_start_random_models(self):
        """Gets the current start_random_models"""
        self._validate_start_random_models()
        if self.start_random_models == "auto":
            if self._get_mode() == "Explain":
                return 1
            if self._get_mode() == "Perform":
                return 5
            if self._get_mode() == "Compete":
                return 10
            if self._get_mode() == "Optuna":
                return 1  # just 1, because it will be tuned by Optuna
        else:
            return deepcopy(self.start_random_models)

    def _get_hill_climbing_steps(self):
        """Gets the current hill_climbing_steps"""
        self._validate_hill_climbing_steps()
        if self.hill_climbing_steps == "auto":
            if self._get_mode() == "Explain":
                return 0
            if self._get_mode() == "Perform":
                return 2
            if self._get_mode() == "Compete":
                return 2
            if self._get_mode() == "Optuna":
                return 0  # all tuning is done in Optuna
        else:
            return deepcopy(self.hill_climbing_steps)

    def _get_top_models_to_improve(self):
        """Gets the current top_models_to_improve"""
        self._validate_top_models_to_improve()
        if self.top_models_to_improve == "auto":
            if self._get_mode() == "Explain":
                return 0
            if self._get_mode() == "Perform":
                return 2
            if self._get_mode() == "Compete":
                return 3
            if self._get_mode() == "Optuna":
                return 0
        else:
            return deepcopy(self.top_models_to_improve)

    def _get_boost_on_errors(self):
        """Gets the current boost_on_errors"""
        self._validate_boost_on_errors()
        if self.boost_on_errors == "auto":
            return False
        else:
            return deepcopy(self.boost_on_errors)

    def _get_kmeans_features(self):
        """Gets the current kmeans_features"""
        self._validate_kmeans_features()
        if self.kmeans_features == "auto":
            return False
        else:
            return deepcopy(self.kmeans_features)

    def _get_mix_encoding(self):
        """Gets the current mix_encoding"""
        self._validate_mix_encoding()
        if self.mix_encoding == "auto":
            if self._get_mode() == "Explain":
                return False
            if self._get_mode() == "Perform":
                return False
            if self._get_mode() == "Compete":
                return True
            if self._get_mode() == "Optuna":
                return False
        else:
            return deepcopy(self.mix_encoding)

    def _get_max_single_prediction_time(self):
        """Gets the current max_single_prediction_time"""
        self._validate_max_single_prediction_time()
        if self.max_single_prediction_time is None:
            if self._get_mode() == "Perform":
                return 0.5  # prediction time should be under 0.5 second
            return None
        else:
            return deepcopy(self.max_single_prediction_time)

    def _get_optuna_time_budget(self):
        """Gets the current optuna_time_budget"""
        self._validate_optuna_time_budget()

        if self.optuna_time_budget is None:
            if self._get_mode() == "Optuna":
                return 3600
            return None
        else:
            if self._get_mode() != "Optuna":
                # use only for mode Optuna
                return None
            return deepcopy(self.optuna_time_budget)

    def _get_optuna_init_params(self):
        """Gets the current optuna_init_params"""
        self._validate_optuna_init_params()
        if self._get_mode() != "Optuna":
            # use only for mode Optuna
            return {}
        return deepcopy(self.optuna_init_params)

    def _get_optuna_verbose(self):
        """Gets the current optuna_verbose"""
        self._validate_optuna_verbose()
        # use only for mode Optuna
        if self._get_mode() != "Optuna":
            return True
        return deepcopy(self.optuna_verbose)

    def _get_n_jobs(self):
        """Gets the current n_jobs"""
        self._validate_n_jobs()
        return deepcopy(self.n_jobs)

    def _get_random_state(self):
        """Gets the current random_state"""
        self._validate_random_state()
        return deepcopy(self.random_state)

    def _validate_mode(self):
        """Validates mode parameter"""
        valid_modes = ["Explain", "Perform", "Compete", "Optuna"]
        if self.mode not in valid_modes:
            raise ValueError(
                f"Expected 'mode' to be {' or '.join(valid_modes)}, got '{self.mode}'"
            )

    def _validate_ml_task(self):
        """Validates ml_task parameter"""
        if isinstance(self.ml_task, str) and self.ml_task == "auto":
            return

        if self.ml_task not in AlgorithmsRegistry.get_supported_ml_tasks():
            raise ValueError(
                f"Expected 'ml_task' to be {' or '.join(AlgorithmsRegistry.get_supported_ml_tasks())}, got '{self.ml_task}''"
            )

    def _validate_results_path(self):
        """Validates path parameter"""
        if self.results_path is None or isinstance(self.results_path, str):
            return

        raise ValueError(
            f"Expected 'results_path' to be of type string, got '{type(self.results_path)}''"
        )

    def _validate_total_time_limit(self):
        """Validates total_time_limit parameter"""
        if self.total_time_limit is None:
            return
        if self.total_time_limit is not None:
            check_greater_than_zero_integer(self.total_time_limit, "total_time_limit")

    def _validate_model_time_limit(self):
        """Validates model_time_limit parameter"""
        if self.model_time_limit is not None:
            check_greater_than_zero_integer(self.model_time_limit, "model_time_limit")

    def _validate_algorithms(self):
        """Validates algorithms parameter"""
        if isinstance(self.algorithms, str) and self.algorithms == "auto":
            return

        for algo in self.algorithms:
            if algo not in list(AlgorithmsRegistry.registry[self._ml_task].keys()):
                raise ValueError(
                    f"The algorithm {algo} is not allowed to use for ML task: {self._ml_task}. Allowed algorithms: {list(AlgorithmsRegistry.registry[self._ml_task].keys())}"
                )

    def _validate_train_ensemble(self):
        """Validates train_ensemble parameter"""
        # `train_ensemble` defaults to True, no further checking required
        check_bool(self.train_ensemble, "train_ensemble")

    def _validate_stack_models(self):
        """Validates stack_models parameter"""
        # `stack_models` defaults to "auto". If "auto" return, else check if is valid bool
        if isinstance(self.stack_models, str) and self.stack_models == "auto":
            return

        check_bool(self.stack_models, "stack_models")

    def _validate_eval_metric(self):
        """Validates eval_metric parameter"""
        if isinstance(self.eval_metric, types.FunctionType):
            return

        if isinstance(self.eval_metric, str) and self.eval_metric == "auto":
            return

        if (self._get_ml_task() == BINARY_CLASSIFICATION) and self.eval_metric not in [
            "logloss",
            "auc",
            "f1",
            "f1_micro",
            "f1_macro",
            "f1_weighted",
            "average_precision",
            "accuracy",
        ]:
            raise ValueError(
                f"Metric {self.eval_metric} is not allowed in ML task: {self._get_ml_task()}. \
                    Use 'logloss', 'auc', 'f1', 'f1_micro', 'f1_macro', 'f1_weighted', 'average_precision', or 'accuracy'"
            )

        elif (
            self._get_ml_task() == MULTICLASS_CLASSIFICATION
        ) and self.eval_metric not in [
            "logloss", "f1", "f1_micro", "f1_macro", "f1_weighted", "accuracy"
        ]:
            raise ValueError(
                f"Metric {self.eval_metric} is not allowed in ML task: {self._get_ml_task()}. \
                    Use 'logloss', 'f1', 'f1_micro', 'f1_macro', 'f1_weighted', or 'accuracy'"
            )

        elif self._get_ml_task() == REGRESSION and self.eval_metric not in [
            "rmse",
            "mse",
            "mae",
            "r2",
            "mape",
            "spearman",
            "pearson",
        ]:
            raise ValueError(
                f"Metric {self.eval_metric} is not allowed in ML task: {self._get_ml_task()}. \
                Use 'rmse', 'mse', 'mae', 'r2', 'mape', 'spearman', or 'pearson'"
            )

    def _validate_validation_strategy(self):
        """Validates validation parameter"""
        if (
            isinstance(self.validation_strategy, str)
            and self.validation_strategy == "auto"
        ):
            return

        # only validation_type is mandatory
        # other parameters of validations
        # have defaults set in their constructors
        required_keys = ["validation_type"]
        if type(self.validation_strategy) is not dict:
            raise ValueError(
                f"Expected 'validation_strategy' to be a dict, got '{type(self.validation_strategy)}'"
            )
        if not all(key in self.validation_strategy for key in required_keys):
            raise ValueError(f"Expected dict with keys: {' , '.join(required_keys)}")

    def _validate_verbose(self):
        """Validates verbose parameter"""
        check_positive_integer(self.verbose, "verbose")

    def _validate_explain_level(self):
        """Validates explain_level parameter"""
        if isinstance(self.explain_level, str) and self.explain_level == "auto":
            return
        valid_explain_levels = [0, 1, 2]
        # Check if explain level is 0 or greater integer
        if not (
            isinstance(self.explain_level, int)
            and self.explain_level in valid_explain_levels
        ):
            raise ValueError(
                f"Expected 'explain_level' to be {' or '.join([str(x) for x in valid_explain_levels])}, got '{self.explain_level}'"
            )

    def _validate_golden_features(self):
        """Validates golden_features parameter"""
        if isinstance(self.golden_features, str) and self.golden_features == "auto":
            return
        if isinstance(self.golden_features, int):
            return
        check_bool(self.golden_features, "golden_features")

    def _validate_features_selection(self):
        """Validates features_selection parameter"""
        if (
            isinstance(self.features_selection, str)
            and self.features_selection == "auto"
        ):
            return
        check_bool(self.features_selection, "features_selection")

    def _validate_start_random_models(self):
        """Validates start_random_models parameter"""
        if (
            isinstance(self.start_random_models, str)
            and self.start_random_models == "auto"
        ):
            return
        check_greater_than_zero_integer(self.start_random_models, "start_random_models")

    def _validate_hill_climbing_steps(self):
        """Validates hill_climbing_steps parameter"""
        if (
            isinstance(self.hill_climbing_steps, str)
            and self.hill_climbing_steps == "auto"
        ):
            return
        check_positive_integer(self.hill_climbing_steps, "hill_climbing_steps")

    def _validate_top_models_to_improve(self):
        """Validates top_models_to_improve parameter"""
        if (
            isinstance(self.top_models_to_improve, str)
            and self.top_models_to_improve == "auto"
        ):
            return
        check_positive_integer(self.top_models_to_improve, "top_models_to_improve")

    def _validate_boost_on_errors(self):
        """Validates boost_on_errors parameter"""
        if isinstance(self.boost_on_errors, str) and self.boost_on_errors == "auto":
            return
        check_bool(self.boost_on_errors, "boost_on_errors")

    def _validate_kmeans_features(self):
        """Validates kmeans_features parameter"""
        if isinstance(self.kmeans_features, str) and self.kmeans_features == "auto":
            return
        check_bool(self.kmeans_features, "kmeans_features")

    def _validate_mix_encoding(self):
        """Validates mix_encoding parameter"""
        if isinstance(self.mix_encoding, str) and self.mix_encoding == "auto":
            return
        check_bool(self.mix_encoding, "mix_encoding")

    def _validate_max_single_prediction_time(self):
        """Validates max_single_prediction_time parameter"""
        if self.max_single_prediction_time is None:
            return
        check_greater_than_zero_integer_or_float(
            self.max_single_prediction_time, "max_single_prediction_time"
        )

    def _validate_optuna_time_budget(self):
        """Validates optuna_time_budget parameter"""
        if self.optuna_time_budget is None:
            return
        check_greater_than_zero_integer(self.optuna_time_budget, "optuna_time_budget")

    def _validate_optuna_init_params(self):
        """Validates optuna_init_params parameter"""
        if self.optuna_init_params is None:
            return
        if type(self.optuna_init_params) is not dict:
            raise ValueError(
                f"Expected 'optuna_init_params' to be a dict, got '{type(self.optuna_init_params)}'"
            )

    def _validate_optuna_verbose(self):
        """Validates optuna_verbose parameter"""
        if self.optuna_verbose is None:
            return
        check_bool(self.optuna_verbose, "optuna_verbose")

    def _validate_n_jobs(self):
        """Validates mix_encoding parameter"""
        check_integer(self.n_jobs, "n_jobs")

    def _validate_random_state(self):
        """Validates random_state parameter"""
        check_positive_integer(self.random_state, "random_state")

    def _validate_fairness_metric(self):
        """Validates fariness_metric parameter"""
        if isinstance(self.fairness_metric, str) and self.fairness_metric == "auto":
            return

        if (
            self._get_ml_task() in [BINARY_CLASSIFICATION, MULTICLASS_CLASSIFICATION]
        ) and self.fairness_metric not in [
            "demographic_parity_difference",
            "demographic_parity_ratio",
            "equalized_odds_difference",
            "equalized_odds_ratio",
        ]:
            raise ValueError(
                f"Metric {self.fairness_metric} is not allowed in ML task: {self._get_ml_task()}. \
                    Use `demographic_parity_difference`, `demographic_parity_ratio`, `equalized_odds_difference` or `equalized_odds_ratio`"
            )
        if (self._get_ml_task() == REGRESSION) and self.fairness_metric not in [
            "group_loss_difference",
            "group_loss_ratio",
        ]:
            raise ValueError(
                f"Metric {self.fairness_metric} is not allowed in ML task: {self._get_ml_task()}. \
                    Use `group_loss`"
            )

    def _get_fairness_metric(self):
        """Gets the fairness metric"""
        self._validate_fairness_metric()
        if self.fairness_metric == "auto":
            if self._get_ml_task() == BINARY_CLASSIFICATION:
                return "demographic_parity_ratio"
            if self._get_ml_task() == REGRESSION:
                return "group_loss_ratio"
            if self._get_ml_task() == MULTICLASS_CLASSIFICATION:
                return "demographic_parity_ratio"
        else:
            return deepcopy(self.fairness_metric)

    def _get_fairness_threshold(self):
        """Gets the fairness threshold"""
        if self.fairness_threshold == "auto":
            if self._get_ml_task() in [
                BINARY_CLASSIFICATION,
                MULTICLASS_CLASSIFICATION,
            ]:
                thresholds = {
                    "demographic_parity_difference": 0.1,
                    "demographic_parity_ratio": 0.8,
                    "equalized_odds_difference": 0.1,
                    "equalized_odds_ratio": 0.8,
                }
                return thresholds.get(self._fairness_metric, 0.8)
            elif self._get_ml_task() == REGRESSION:
                thresholds = {
                    "group_loss_ratio": 0.8,
                }
                if self._fairness_metric == "group_loss_difference":
                    raise AutoMLException(
                        "We can't set default fairness threshold value. Please set `fairness_threshold` value in AutoML constructor."
                    )
                return thresholds.get(self._fairness_metric, 0.8)
        else:
            return deepcopy(self.fairness_threshold)

    def _get_privileged_groups(self):
        """Gets privileged groups for fair training"""
        if self.privileged_groups == "auto":
            return []
        else:
            return deepcopy(self.privileged_groups)

    def _get_underprivileged_groups(self):
        """Gets underprivileged groups for fair training"""
        if self.underprivileged_groups == "auto":
            return []
        else:
            return deepcopy(self.underprivileged_groups)

    def to_json(self):
        if self._best_model is None:
            return None

        return {
            "best_model": self._best_model.to_json(),
            "threshold": self._threshold,
            "ml_task": self._ml_task,
        }

    def from_json(self, json_data):
        if json_data["best_model"]["algorithm_short_name"] == "Ensemble":
            self._best_model = Ensemble()
            self._best_model.from_json(json_data["best_model"])
        else:
            self._best_model = ModelFramework(json_data["best_model"].get("params"))
            self._best_model.from_json(json_data["best_model"])
        self._threshold = json_data.get("threshold")

        self._ml_task = json_data.get("ml_task")

    _report_html_version = 15

    report_style = REPORT_STYLE

    def _md_to_html(self, md_fname, page_type, dir_path, me=None):
        import base64
        import re

        import markdown

        if not os.path.exists(md_fname):
            return None
        content = ""
        with open(md_fname) as fin:
            content = fin.read()

        if page_type == f"automl-report-main-{self._id}":
            # Older leaderboards repeated model links in a separate blueprint
            # list. Keep the diagrams in model reports and use the table to open them.
            content = re.sub(
                r"(?ms)^## Model blueprints[ \t]*\r?\n.*?(?=^#{1,2}[ \t]|\Z)",
                "", content,
            )

        # Older reports can omit the blank line between a table and a chart heading.
        content = re.sub(r"(?m)^(\|[^\n]*\|)\r?\n(?=#{1,6}\s)", r"\1\n\n", content)
        content = content.replace("README.md", "README.html")
        content_html = markdown.markdown(
            content, extensions=["markdown.extensions.tables"]
        )
        content_html = content_html.replace("<img ", '<img class="mljar-figure" ')
        content_html = content_html.replace("<table>", '<table class="styled-table">')

        # replace png figures to base64
        for f in os.listdir(dir_path):
            if ".png" in f:
                encoded_string = ""
                with open(os.path.join(dir_path, f), "rb") as image_file:
                    encoded_string = base64.b64encode(image_file.read())
                    encoded_string = encoded_string.decode("utf-8")
                encoded_figure = f"data:image/png;base64, {encoded_string}"
                content_html = content_html.replace(f, encoded_figure)

        # insert svg figures
        for f in os.listdir(dir_path):
            if ".svg" in f:
                with open(os.path.join(dir_path, f), "rb") as image_file:
                    svg_plot = image_file.read()
                    svg_plot = svg_plot.decode("utf-8")

                arr = content_html.split("\n")
                new_content = []
                for i in arr:
                    if f in i:
                        new_content += [f'<div class="mljar-svg">{svg_plot}</div>']
                    else:
                        new_content += [i]
                content_html = "\n".join(new_content)

        # change links
        if page_type == f"automl-report-main-{self._id}":
            for f in os.listdir(dir_path):
                if os.path.exists(os.path.join(dir_path, f, "README.md")):
                    old = f'href="{f}/README.html"'
                    new = f"onclick=\"toggleShow('{f}-{self._id}');toggleShow('automl-report-main-{self._id}')\" "
                    content_html = content_html.replace(old, new)

        # other links
        if me is not None:
            old = 'href="../README.html"'
            new = f"onclick=\"toggleShow('{me}-{self._id}');toggleShow('automl-report-main-{self._id}')\" "
            content_html = content_html.replace(old, new)
            content_html = content_html.replace(
                'href="../golden_features_recurrence/discovery.json"',
                'href="golden_features_recurrence/discovery.json"',
            )
            # Blueprint member links navigate between inline model reports.
            from urllib.parse import quote

            # Inline model sections still link to files in their model directory.
            for filename in os.listdir(dir_path):
                if filename != "README.md" and os.path.isfile(os.path.join(dir_path, filename)):
                    content_html = content_html.replace(
                        f'href="{filename}"',
                        f'href="{quote(me, safe="")}/{quote(filename, safe="")}"',
                    )

            for model_name in self._model_subpaths:
                old = f'href="../{quote(model_name, safe="")}/README.md"'
                new = (
                    f'href="#" onclick="toggleShow(\'{model_name}-{self._id}\');'
                    f'toggleShow(\'{me}-{self._id}\')"'
                )
                content_html = content_html.replace(old, new)

        content_html = style_report_content(
            content_html, main=page_type == f"automl-report-main-{self._id}"
        )
        beginning = ""

        if page_type == f"automl-report-main-{self._id}":
            beginning += (
                '<div class="mljar-report-brand">'
                f'<img src="{REPORT_BRAND_LOGO}" alt="" width="28" height="28">'
                '<span><b>MLJAR AutoML</b></span></div>\n'
            )
            if os.path.exists(os.path.join(self._results_path, "optuna/README.md")):
                beginning += f"<h2><a onclick=\"toggleShow('optuna-{self._id}');toggleShow('automl-report-main-{self._id}')\" >&#187; Optuna Params Tuning Report</a></h2>"

        content_html = beginning + content_html

        return content_html

    def _show_report(self, main_readme_html, width=900, height=1200):
        from IPython.display import HTML, IFrame

        if os.environ.get("KAGGLE_KERNEL_RUN_TYPE") is None:
            with open(main_readme_html) as fin:
                return HTML(fin.read())
        else:
            return IFrame(main_readme_html, width=width, height=height)

    def _report(self, width=900, height=1200):
        self._results_path = self._get_results_path()
        main_readme_html = os.path.join(self._results_path, "README.html")

        report_version = (
            f'<meta name="mljar-report-version" content="{self._report_html_version}">'
        )
        if os.path.exists(main_readme_html):
            with open(main_readme_html) as fin:
                cached_report = fin.read()
            if report_version in cached_report:
                return self._show_report(main_readme_html, width, height)
            # Rebuild older HTML from the saved Markdown without retraining.

        body = ""
        fname = os.path.join(self._results_path, "README.md")
        body += (
            f'<div id="automl-report-main-{self._id}">\n'
            + self._md_to_html(fname, f"automl-report-main-{self._id}", self._results_path)
            + "\n\n</div>\n\n"
        )

        for f in os.listdir(self._results_path):
            fname = os.path.join(self._results_path, f, "README.md")
            if os.path.exists(fname):
                body += (
                    f'<div id="{f}-{self._id}" style="display: none">\n'
                    + self._md_to_html(
                        fname, "sub", os.path.join(self._results_path, f), f
                    )
                    + "\n\n</div>\n\n"
                )

        body += """
    <script>
        function toggleShow(elementId) {
            var x = document.getElementById(elementId);
            if (x.style.display === "none") {
                x.style.display = "block";
            } else {
                x.style.display = "none";
            }
        }
    </script>
        """

        report_content = f"""
<!DOCTYPE html>
<html>
<head>
    <meta charset="utf-8">
    {report_version}
    <meta name="viewport" content="width=device-width, initial-scale=1">
    <style>
    {self.report_style}
    </style>
</head>
<body>
    <div class="mljar-automl-report mljar-automl-report-{self._id}">
    {body}
    </div>
</body>
</html>
"""
        with open(main_readme_html, "w") as fout:
            fout.write(report_content)

        return self._show_report(main_readme_html, width, height)

    def _report_structured(self, format="markdown", model_name=None):
        self._results_path = self._get_results_path()
        if self._fit_level != "finished":
            self.load(self._results_path)
        elif self._models is None or len(self._models) == 0:
            # Handle objects where fit() returned early because results already exist.
            # In that case, fit_level can be "finished" but models might not be loaded.
            self.load(self._results_path)

        if self._models is None or len(self._models) == 0:
            raise AutoMLException(
                "This model has not been fitted yet. Please call `fit()` first."
            )

        if format not in ["markdown", "dict", "json"]:
            raise ValueError(
                f"Wrong format '{format}'. Allowed formats are: markdown, dict, json."
            )

        payload = build_structured_report(self)
        save_structured_report(payload, self._results_path)

        try:
            output_payload = build_compact_view(payload, model_name)
        except ValueError as e:
            raise AutoMLException(str(e))

        if format == "dict":
            return output_payload
        if format == "json":
            return json.dumps(output_payload, indent=4)
        return to_markdown(output_payload, model_name)

    def _need_retrain(self, X, y, sample_weight, decrease):
        if self._best_model is None:
            self.load(self.results_path)
        metric = self._best_model.get_metric()

        X, y, sample_weight, _ = ExcludeRowsMissingTarget.transform(
            X, y, sample_weight, warn=True
        )

        if self._ml_task == BINARY_CLASSIFICATION:
            prediction = self._predict_proba(X)[:, 1]
        elif self._ml_task == MULTICLASS_CLASSIFICATION:
            prediction = self._predict_proba(X)
        else:
            prediction = self._predict(X)

        new_score = metric(y, prediction, sample_weight)
        old_score = self._best_model.get_final_loss()

        change = np.abs((old_score - new_score) / old_score)

        # always minimize the score
        if new_score > old_score:
            self.verbose_print(
                f"Model performance decreased by {np.round(change*100.0,2)}%"
            )
            return change > decrease
        else:
            self.verbose_print(
                f"Model performance increased by {np.round(change*100.0,2)}%"
            )
            return False
