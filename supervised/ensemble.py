import copy
import json
import logging
import os
import time
import uuid

import numpy as np
import pandas as pd

from supervised.algorithms.registry import (
    BINARY_CLASSIFICATION,
    MULTICLASS_CLASSIFICATION,
    REGRESSION,
)
from supervised.exceptions import NotTrainedException
from supervised.model_framework import ModelFramework
from supervised.prediction import PredictionContext
from supervised.utils.additional_metrics import AdditionalMetrics
from supervised.utils.artifact_paths import portable_artifact_path, resolve_artifact_path
from supervised.utils.config import LOG_LEVEL
from supervised.utils.jsonencoder import MLJSONEncoder
from supervised.utils.metric import Metric
from supervised.utils.validation_scores import (
    average_fold_predictions, has_fold_index, mean_fold_score,
)

logger = logging.getLogger(__name__)
logger.setLevel(LOG_LEVEL)

from tabulate import tabulate

from supervised.utils.learning_curves import LearningCurves

_SELECTION_ROUNDS = 30


class Ensemble:
    algorithm_name = "Greedy Ensemble"
    algorithm_short_name = "Ensemble"

    def __init__(
        self,
        optimize_metric="logloss",
        ml_task=BINARY_CLASSIFICATION,
        is_stacked=False,
        max_single_prediction_time=None,
        fairness_metric=None,
        fairness_threshold=None,
        privileged_groups=None,
        underprivileged_groups=None,
        max_models=None,
        min_new_model_improvement=0.01,
        family_policy=None,
        validation_score_aggregation="pooled_oof",
    ):
        if max_models is not None and (type(max_models) is not int or max_models < 1):
            raise ValueError("max_models must be a positive integer or None")
        self.max_models = max_models
        if (not isinstance(min_new_model_improvement, (int, float, np.number))
                or isinstance(min_new_model_improvement, bool)
                or not np.isfinite(min_new_model_improvement)
                or not 0 <= min_new_model_improvement <= 1):
            raise ValueError("min_new_model_improvement must be between 0 and 1")
        self.min_new_model_improvement = float(min_new_model_improvement)
        if validation_score_aggregation not in ("mean_fold", "pooled_oof"):
            raise ValueError("Unknown ensemble validation score aggregation")
        self.validation_score_aggregation = validation_score_aggregation
        self.selection_history = []
        self.family_policy = copy.deepcopy(family_policy)
        self.candidate_filter = None
        self.library_version = "0.1"
        self.uid = str(uuid.uuid4())

        self.metric = Metric({"name": optimize_metric})
        self.best_loss = self.metric.get_maximum()  # the best loss obtained by ensemble
        self.models_map = None
        self.selected_models = []
        self.train_time = None
        self.total_best_sum = None  # total sum of predictions, the oof of ensemble
        self.target = None
        self.target_columns = None
        self.sample_weight = None
        self._ml_task = ml_task
        self._optimize_metric = optimize_metric
        self._is_stacked = is_stacked

        self._additional_metrics = None
        self._threshold = None
        self._name = "Ensemble_Stacked" if is_stacked else "Ensemble"
        self._scores = []
        self.oof_predictions = None
        self._oof_predictions_fname = None
        self._validation_predictions_fname = None
        self._single_prediction_time = None  # prediction time on single sample
        self._max_single_prediction_time = max_single_prediction_time
        self.model_prediction_time = {}

        self._fairness_metric = fairness_metric
        self._fairness_threshold = fairness_threshold
        self._privileged_groups = privileged_groups
        self._underprivileged_groups = underprivileged_groups
        self._is_fair = None
        self.sensitive_features = None

    def get_train_time(self):
        return self.train_time

    def get_final_loss(self):
        return self.best_loss

    def is_valid(self):
        return len(self.selected_models) > 1

    def is_fast_enough(self, max_single_prediction_time):
        # dont need to check
        if max_single_prediction_time is None:
            return True

        # no iformation about prediction time
        if self._single_prediction_time is None:
            return True

        return self._single_prediction_time < max_single_prediction_time

    def get_type(self):
        prefix = ""  # "Stacked" if self._is_stacked else ""
        return prefix + self.algorithm_short_name

    def get_name(self):
        return self._name

    def involved_model_names(self):
        """Returns the list of all models involved in the current model.
        For single model, it returns the list with the name of the model.
        For ensemble model, it returns the list with the name of the ensemble and all internal models
        (used to build ensemble).
        For single model but trained on stacked data, it returns the list with the name of the model
        (names of models used in stacking are not included)."""
        if self.selected_models is None or not self.selected_models:
            return [self._name]
        l = []
        for m in self.selected_models:
            l += m["model"].involved_model_names()
        return [self._name] + l

    def get_metric_name(self):
        return self.metric.name

    def get_metric(self):
        return self.metric

    def get_validation_predictions(self):
        if self.total_best_sum is not None:
            frame = self.total_best_sum.copy(deep=True)
            frame[self.target.columns] = self.target
            if self.sample_weight is not None:
                frame["sample_weight"] = self.sample_weight
            if self.sensitive_features is not None:
                frame[self.sensitive_features.columns] = self.sensitive_features
            return frame
        if self._validation_predictions_fname is not None:
            return pd.read_csv(
                self._validation_predictions_fname, index_col=[0, 1],
                float_precision="round_trip",
            )
        return None

    def get_out_of_folds(self):
        """Needed when ensemble is treated as model and we want to compute additional metrics for it"""
        # single prediction (in case of binary classification and regression)
        if self.oof_predictions is not None:
            return self.oof_predictions.copy(deep=True)

        if self._oof_predictions_fname is not None:
            self.oof_predictions = pd.read_csv(self._oof_predictions_fname)
            return self.oof_predictions.copy(deep=True)

        self.oof_predictions = average_fold_predictions(self.get_validation_predictions())
        return self.oof_predictions.copy(deep=True)

    def _get_mean(self, oof_selected, best_sum, best_count):
        resp = copy.deepcopy(oof_selected)
        if best_count > 1:
            resp += best_sum
            resp /= float(best_count)
        return resp

    @staticmethod
    def family_policy_for_rows(rows):
        """Resolve the RC14 Compete policy once, before resampling or CV."""
        if not isinstance(rows, (int, np.integer)) or isinstance(rows, bool) or rows < 1:
            raise ValueError("training rows must be a positive integer")
        limit = None
        for upper, cap in [(999, 1), (4999, 2), (9999, 3), (14999, 4), (20000, 5)]:
            if rows <= upper:
                limit = cap
                break
        return {"version": "rc14_family_limit_v1", "training_rows": int(rows),
                "max_models_per_family": limit}

    def filter_candidates(self, oofs):
        """Shortlist configurations by saved validation loss, retaining input order."""
        if self.family_policy is None:
            return oofs
        if self.family_policy["version"] != "rc14_family_limit_v1":
            raise ValueError("Unknown ensemble family policy version")
        limit = self.family_policy["max_models_per_family"]
        families = {}
        ineligible = {}
        for name in oofs:
            model = self.models_map[name]
            if self._fairness_metric is not None and not model.is_fair():
                ineligible[name] = "fairness"
                continue
            if (self._max_single_prediction_time is not None
                    and self._prediction_cost([name]) > self._max_single_prediction_time):
                ineligible[name] = "prediction_time"
                continue
            loss = model.get_final_loss()
            if loss is None or not np.isfinite(loss):
                ineligible[name] = "nonfinite_validation_loss"
                continue
            family = model.get_type()
            families.setdefault(family, []).append(name)
        included = set()
        for names in families.values():
            if limit is None or len(names) <= limit:
                included.update(names)
            else:
                # ModelFramework stores losses in lower-is-better form, including AUC.
                # Python's stable sort preserves original order for equal scores.
                ranked = sorted(names, key=lambda name: self.models_map[name].get_final_loss())
                included.update(ranked[:limit])
        self.candidate_filter = {
            **copy.deepcopy(self.family_policy),
            "ineligible": ineligible,
            "families": {family: {
                "included": [name for name in names if name in included],
                "excluded": [name for name in names if name not in included],
            } for family, names in families.items()},
        }
        return {name: predictions for name, predictions in oofs.items() if name in included}

    def get_oof_matrix(self, models, stacked_models=None):
        # remember models, will be needed in predictions
        self.models_map = {m.get_name(): m for m in models}

        if self._max_single_prediction_time is not None:
            from supervised.prediction import prediction_dependencies

            self.model_prediction_time = {
                m.get_name(): m._single_prediction_time for m in models
            }
            self._prediction_dependencies = {}
            self._dependency_times = {}
            for model in models:
                dependencies = prediction_dependencies(model, stacked_models)
                self._prediction_dependencies[model.get_name()] = set(dependencies)
                measured = getattr(model, "_prediction_time_by_model", {})
                for name, dependency in dependencies.items():
                    own = getattr(dependency, "_prediction_time_by_model", {})
                    cost = measured.get(name, own.get(name, dependency._single_prediction_time))
                    self._dependency_times[name] = cost or 0.0

            if not [
                m for m in models if m.is_fast_enough(self._max_single_prediction_time)
            ]:
                raise NotTrainedException(
                    "Can't contruct ensemble with prediction time smaller than limit."
                )

        # check if we can construct fair ensemble
        if self._fairness_metric is not None:
            if not [m for m in models if m.is_fair()]:
                raise NotTrainedException("Can't contruct fair ensemble.")

        oofs = {}
        sensitive_features = None
        fold_scoring = None
        reference = None
        for m in models:
            # do not use model with RandomFeature
            if "RandomFeature" in m.get_name():
                continue

            # ensemble only the same level of stack
            # if m._is_stacked != self._is_stacked:
            #    continue
            get_folds = getattr(m, "get_validation_predictions", lambda: None)
            oof = get_folds()
            has_folds = oof is not None and has_fold_index(oof)
            if fold_scoring is not None and has_folds != fold_scoring:
                raise NotTrainedException(
                    "Cannot mix legacy averaged predictions with fold-level validation "
                    "predictions. Retrain the candidates in a new results directory."
                )
            fold_scoring = has_folds
            if oof is None:
                oof = m.get_out_of_folds()
            target_cols = [c for c in oof if "target" in c]
            if reference is not None and (
                not oof.index.equals(reference.index)
                # Inverse target scaling can introduce harmless round-off.
                or not np.allclose(oof[target_cols], reference[target_cols], rtol=1e-7, atol=1e-8)
            ):
                raise NotTrainedException("Ensemble candidates must use the same validation folds and rows.")
            reference = oof
            prediction_cols = [c for c in oof.columns if "prediction" in c]
            oofs[m.get_name()] = oof[prediction_cols]  # oof["prediction"]
            if self.target is None:
                self.target_columns = [c for c in oof.columns if "target" in c]
                self.target = oof[
                    self.target_columns
                ]  # it will be needed for computing advance model statistics

            if self.sample_weight is None and "sample_weight" in oof.columns:
                self.sample_weight = oof["sample_weight"]

            sensitive_cols = [c for c in oof.columns if "sensitive" in c]
            if sensitive_cols and sensitive_features is None:
                sensitive_features = oof[sensitive_cols]

        return oofs, self.target, self.sample_weight, sensitive_features

    def get_additional_metrics(self):
        if self._additional_metrics is None:
            logger.debug("Get additional metrics for Ensemble")
            # 'target' - the target after processing used for model training
            # 'prediction' - out of folds predictions of the model
            oof_predictions = self.get_out_of_folds()
            prediction_cols = [c for c in oof_predictions.columns if "prediction" in c]
            target_cols = [c for c in oof_predictions.columns if "target" in c]

            oof_preds = oof_predictions[prediction_cols]
            if self._ml_task == MULTICLASS_CLASSIFICATION:
                cols = oof_preds.columns.tolist()
                # prediction_
                labels = {i: v[11:] for i, v in enumerate(cols)}

                oof_preds["label"] = np.argmax(
                    np.array(oof_preds[prediction_cols]), axis=1
                )
                oof_preds["label"] = oof_preds["label"].map(labels)

            sample_weight = None
            if "sample_weight" in oof_predictions.columns:
                sample_weight = oof_predictions["sample_weight"]

            self._additional_metrics = AdditionalMetrics.compute(
                oof_predictions[target_cols],
                oof_preds,
                sample_weight,
                self._ml_task,
                (oof_predictions[[c for c in oof_predictions if "sensitive" in c]]
                 if self.sensitive_features is not None else None),
                self._fairness_metric
                if self._ml_task != REGRESSION
                else f"{self._fairness_metric}@{self.get_metric_name()}",
                self._fairness_threshold,
                self._privileged_groups,
                self._underprivileged_groups,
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
        return False

    def _prediction_cost(self, names):
        if not hasattr(self, "_prediction_dependencies"):
            return sum(self.model_prediction_time.get(n) or 0.0 for n in set(names))
        dependencies = set()
        for name in names:
            dependencies.update(self._prediction_dependencies.get(name, {name}))
        return sum(self._dependency_times.get(name, 0.0) for name in dependencies)

    def relative_improvement(self, previous, current):
        """Relative error reduction; negative AUC is converted to 1 - AUC."""
        if not self.metric.improvement(previous=previous, current=current):
            return 0.0
        if Metric.optimize_negative(self.metric.name):
            error = max(0.0, 1.0 + previous)
        else:
            # Losses are nonnegative for built-in regression/log-loss metrics.
            # Absolute magnitude also supports signed user-defined losses.
            error = abs(previous)
        gain = previous - current if self.metric.get_minimize_direction() else current - previous
        return float(gain / max(error, np.finfo(float).eps))

    def fit(self, oofs, y, sample_weight=None, sensitive_features=None):
        oofs = self.filter_candidates(oofs)
        if not oofs:
            raise NotTrainedException("No eligible candidates for ensemble selection.")
        logger.debug("Ensemble.fit")
        self.target = y if isinstance(y, pd.DataFrame) else pd.DataFrame(
            {"target": np.asarray(y).ravel()}, index=next(iter(oofs.values())).index
        )
        self.sample_weight = sample_weight
        self.sensitive_features = sensitive_features
        start_time = time.time()
        selected_algs_cnt = 0  # number of selected algorithms
        self.best_algs = []  # selected algoritms indices from each loop

        # Keep fold-level artifacts, but score one OOF prediction per row.
        # With repeated CV, average that row's predictions before scoring.
        oofs = {name: frame.astype(float) for name, frame in oofs.items()}
        pooled = self.validation_score_aggregation == "pooled_oof"
        score_oofs = {name: average_fold_predictions(frame) for name, frame in oofs.items()} if pooled else oofs
        score_target = average_fold_predictions(self.target) if pooled else y
        score_weights = sample_weight
        if pooled and sample_weight is not None:
            weight_frame = pd.DataFrame({'sample_weight': np.asarray(sample_weight).ravel()}, index=self.target.index)
            score_weights = average_fold_predictions(weight_frame)['sample_weight']
        score_sum = None

        best_sum = None  # sum of best algorihtms
        # Repeated selections adjust weights, even with fewer than 30 candidates.
        for j in range(_SELECTION_ROUNDS):
            min_score = self.metric.get_maximum()
            best_model = None
            trial_scores = {}
            # try to add some algorithm to the best_sum to minimize metric
            for model_name in oofs.keys():
                if (self.max_models is not None
                        and len(set(self.best_algs)) >= self.max_models
                        and model_name not in self.best_algs):
                    continue
                if (
                    self._max_single_prediction_time
                    and model_name in self.model_prediction_time
                ):
                    if (
                        self._prediction_cost(self.best_algs + [model_name])
                        > self._max_single_prediction_time
                    ):
                        continue
                # skip unfair models
                if (
                    self._fairness_metric is not None
                    and not self.models_map[model_name].is_fair()
                ):
                    continue
                y_ens = self._get_mean(score_oofs[model_name], score_sum, j + 1)
                score = (self.metric(score_target, y_ens, score_weights) if pooled
                         else mean_fold_score(self.metric, y, y_ens, sample_weight))
                trial_scores[model_name] = score

            reference = self.best_loss
            if self.best_algs and self.min_new_model_improvement > 0:
                # A new member must beat both the best saved combination and
                # the best available existing-member weight update this round.
                for model_name in set(self.best_algs):
                    score = trial_scores.get(model_name)
                    if score is not None and self.metric.improvement(previous=reference, current=score):
                        reference = score
            rejected = []
            eligible_scores = {}
            for model_name, score in trial_scores.items():
                if (self.best_algs and model_name not in self.best_algs
                        and self.min_new_model_improvement > 0
                        and self.relative_improvement(reference, score) < self.min_new_model_improvement):
                    rejected.append(model_name)
                    continue
                eligible_scores[model_name] = score
                if self.metric.improvement(previous=min_score, current=score):
                    min_score = score
                    best_model = model_name

            if best_model is None:
                continue
            # Prefer an existing member on numerical ties, avoiding a new
            # dependency with no meaningful score gain. Preserve candidate
            # order for ties within the same group to keep selection reproducible.
            for model_name, score in eligible_scores.items():
                if (model_name in self.best_algs
                        and np.isclose(score, min_score, rtol=1e-12, atol=0)):
                    best_model = model_name
                    min_score = score
                    break
            self.selection_history.append(dict(
                round=j + 1, model=best_model, new_member=best_model not in self.best_algs,
                reference_loss=float(reference) if self.best_algs else None,
                selected_loss=float(min_score),
                relative_improvement=self.relative_improvement(reference, min_score) if self.best_algs else None,
                rejected_new_members=rejected,
            ))
            # there is improvement, save it
            # save scores for plotting learning curve
            # if we optimize negative, then we need to multiply by -1.0
            # to save correct values in the learning curve
            sign = -1.0 if Metric.optimize_negative(self.metric.name) else 1.0
            self._scores += [sign * min_score]

            if self.metric.improvement(previous=self.best_loss, current=min_score):
                self.best_loss = min_score
                selected_algs_cnt = j

            self.best_algs.append(best_model)  # save the best algoritm
            score_sum = score_oofs[best_model] if score_sum is None else score_sum + score_oofs[best_model]
            # update best_sum value
            best_sum = (
                oofs[best_model] if best_sum is None else best_sum + oofs[best_model]
            )
            if j == selected_algs_cnt:
                self.total_best_sum = copy.deepcopy(best_sum)

        # end of main loop #

        if not self.best_algs:
            raise NotTrainedException("Ensemble wasn't fitted.")

        # keep oof predictions of ensemble
        self.total_best_sum /= float(selected_algs_cnt + 1)
        self.best_algs = self.best_algs[: (selected_algs_cnt + 1)]

        logger.debug("Selected models for ensemble:")
        for model_name in np.unique(self.best_algs):
            self.selected_models += [
                {
                    "model": self.models_map[model_name],
                    "repeat": float(self.best_algs.count(model_name)),
                }
            ]
            logger.debug(f"{model_name} {self.best_algs.count(model_name)}")

        self._additional_metrics = self.get_additional_metrics()

        self.train_time = time.time() - start_time

    def predict(self, X, X_stacked=None, prediction_context=None):
        if prediction_context is None:
            with PredictionContext() as context:
                return self.predict(X, X_stacked, prediction_context=context)

        logger.debug(
            "Ensemble.predict with {} models".format(len(self.selected_models))
        )
        y_predicted_ensemble = None
        total_repeat = 0.0

        for selected in self.selected_models:
            model = selected["model"]
            repeat = selected["repeat"]
            total_repeat += repeat

            if model._is_stacked:
                y_predicted_from_model = prediction_context.predict(model, X_stacked)
            else:
                y_predicted_from_model = prediction_context.predict(model, X)

            prediction_cols = []
            if self._ml_task in [BINARY_CLASSIFICATION, MULTICLASS_CLASSIFICATION]:
                prediction_cols = [
                    c for c in y_predicted_from_model.columns if "prediction_" in c
                ]
            else:  # REGRESSION
                prediction_cols = ["prediction"]
            y_predicted_from_model = y_predicted_from_model[prediction_cols]
            y_predicted_ensemble = (
                y_predicted_from_model * repeat
                if y_predicted_ensemble is None
                else y_predicted_ensemble + y_predicted_from_model * repeat
            )

        y_predicted_ensemble /= total_repeat

        if self._ml_task == MULTICLASS_CLASSIFICATION:
            cols = y_predicted_ensemble.columns.tolist()
            # prediction_
            labels = {i: v[11:] for i, v in enumerate(cols)}

            y_predicted_ensemble["label"] = np.argmax(
                np.array(y_predicted_ensemble[prediction_cols]), axis=1
            )
            y_predicted_ensemble["label"] = y_predicted_ensemble["label"].map(labels)

        return y_predicted_ensemble

    def to_json(self):
        models_json = []
        for selected in self.selected_models:
            model = selected["model"]
            repeat = selected["repeat"]
            models_json += [{"model": model.to_json(), "repeat": repeat}]

        json_desc = {
            "library_version": self.library_version,
            "algorithm_name": self.algorithm_name,
            "algorithm_short_name": self.algorithm_short_name,
            "uid": self.uid,
            "models": models_json,
            "family_policy": self.family_policy,
            "candidate_filter": self.candidate_filter,
        }
        return json_desc

    def from_json(self, json_desc):
        self.library_version = json_desc.get("library_version", self.library_version)
        self.algorithm_name = json_desc.get("algorithm_name", self.algorithm_name)
        self.algorithm_short_name = json_desc.get(
            "algorithm_short_name", self.algorithm_short_name
        )
        self.uid = json_desc.get("uid", self.uid)
        self.family_policy = copy.deepcopy(json_desc.get("family_policy"))
        self.candidate_filter = copy.deepcopy(json_desc.get("candidate_filter"))
        self.selected_models = []
        models_json = json_desc.get("models")
        for selected in models_json:
            model = selected["model"]
            repeat = selected["repeat"]

            il = ModelFramework(model.get("params"))
            il.from_json(model)
            self.selected_models += [
                # {"model": LearnerFactory.load(model), "repeat": repeat}
                {"model": il, "repeat": repeat}
            ]

    def save(self, results_path, model_subpath):
        model_path = resolve_artifact_path(results_path, model_subpath)
        logger.info(f"Save the ensemble to {model_path}")

        predictions = self.get_out_of_folds()
        predictions_fname = portable_artifact_path(
            model_subpath, "predictions_ensemble.csv"
        )
        self._oof_predictions_fname = resolve_artifact_path(results_path, predictions_fname)
        predictions.to_csv(self._oof_predictions_fname, index=False)

        fold_predictions = self.get_validation_predictions()
        validation_predictions_fname = None
        if fold_predictions is not None and has_fold_index(fold_predictions):
            validation_predictions_fname = portable_artifact_path(
                model_subpath, "predictions_validation_folds.csv"
            )
            self._validation_predictions_fname = resolve_artifact_path(
                results_path, validation_predictions_fname
            )
            fold_predictions.to_csv(self._validation_predictions_fname)

        with open(os.path.join(model_path, "ensemble.json"), "w") as fout:
            ms = []
            for selected in self.selected_models:
                ms += [{"model": selected["model"]._name, "repeat": selected["repeat"]}]

            desc = {
                "name": self._name,
                "ml_task": self._ml_task,
                "optimize_metric": self._optimize_metric,
                "selected_models": ms,
                "predictions_fname": predictions_fname,
                "validation_predictions_fname": validation_predictions_fname,
                "validation_score_aggregation": self.validation_score_aggregation,
                "metric_name": self.get_metric_name(),
                "final_loss": self.get_final_loss(),
                "train_time": self.get_train_time(),
                "is_stacked": self._is_stacked,
                "max_models": self.max_models,
                "min_new_model_improvement": self.min_new_model_improvement,
                "selection_history": self.selection_history,
                "family_policy": self.family_policy,
                "candidate_filter": self.candidate_filter,
            }

            if self._threshold is not None:
                desc["threshold"] = self._threshold
            fout.write(json.dumps(desc, indent=4, cls=MLJSONEncoder))

        LearningCurves.plot_for_ensemble(self._scores, self.metric.name, model_path)

        # call additional metics just to be sure they are computed
        self._additional_metrics = self.get_additional_metrics()

        AdditionalMetrics.save(
            self._additional_metrics, self._ml_task, self.model_markdown(), model_path
        )

        with open(os.path.join(model_path, "status.txt"), "w") as fout:
            fout.write("ALL OK!")

    def model_markdown(self):
        select_models_desc = []
        for selected in self.selected_models:
            select_models_desc += [
                {"model": selected["model"]._name, "repeat": selected["repeat"]}
            ]
        desc = f"# Summary of {self.get_name()}\n\n"
        desc += "[<< Go back](../README.md)\n\n"
        if self.validation_score_aggregation == "pooled_oof":
            sign = -1 if Metric.optimize_negative(self.metric.name) else 1
            desc += f"Pooled OOF {self.metric.name}: **{sign * self.get_final_loss():.6f}**.\n\n"
            desc += "Selection scores all OOF rows together, averaging repeated predictions per row.\n"
            desc += f"New members require {100 * self.min_new_model_improvement:g}% relative error reduction.\n"
        elif self._validation_predictions_fname is not None:
            sign = -1 if Metric.optimize_negative(self.metric.name) else 1
            desc += f"Mean fold {self.metric.name}: **{sign * self.get_final_loss():.6f}**.\n\n"
            desc += (
                "Selection uses the arithmetic mean of the ensemble scores from "
                "all folds and repeats. Additional metrics below use predictions "
                "averaged across repeats.\n"
            )
        desc += "\n## Ensemble structure\n"
        selected = pd.DataFrame(select_models_desc)
        desc += tabulate(selected.values, ["Model", "Weight"], tablefmt="pipe")
        desc += "\n"
        return desc

    @staticmethod
    def load(results_path, model_subpath, models_map):
        model_path = resolve_artifact_path(results_path, model_subpath)
        logger.info(f"Loading ensemble from {model_path}")

        with open(os.path.join(model_path, "ensemble.json")) as file:
            json_desc = json.load(file)

        ensemble = Ensemble(json_desc.get("optimize_metric"), json_desc.get("ml_task"),
                            max_models=json_desc.get("max_models"),
                            min_new_model_improvement=json_desc.get("min_new_model_improvement", 0.0),
                            validation_score_aggregation=json_desc.get("validation_score_aggregation",
                                "mean_fold" if json_desc.get("validation_predictions_fname") else "pooled_oof"),
                            family_policy=json_desc.get("family_policy"))
        ensemble.selection_history = json_desc.get("selection_history", [])
        ensemble.candidate_filter = json_desc.get("candidate_filter")
        ensemble._name = json_desc.get("name", ensemble._name)
        ensemble._threshold = json_desc.get("threshold", ensemble._threshold)
        for m in json_desc.get("selected_models", []):
            ensemble.selected_models += [
                {"model": models_map[m["model"]], "repeat": m["repeat"]}
            ]

        final_loss = json_desc.get("final_loss", ensemble.best_loss)
        # Match ModelFramework: legacy metadata may store a numeric loss as text.
        ensemble.best_loss = None if final_loss is None else float(final_loss)
        ensemble.train_time = json_desc.get("train_time", ensemble.train_time)
        ensemble._is_stacked = json_desc.get("is_stacked", ensemble._is_stacked)
        fold_predictions_fname = json_desc.get("validation_predictions_fname")
        if fold_predictions_fname is not None:
            ensemble._validation_predictions_fname = resolve_artifact_path(
                results_path, fold_predictions_fname
            )
        predictions_fname = json_desc.get("predictions_fname")
        if predictions_fname is not None:
            ensemble._oof_predictions_fname = resolve_artifact_path(
                results_path, predictions_fname
            )

        return ensemble
