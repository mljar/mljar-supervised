import copy
import json
import logging
import os

import numpy as np
import pandas as pd
from sklearn.preprocessing import OneHotEncoder

from supervised.algorithms.catboost import catboost_eval_metric
from supervised.algorithms.lightgbm import lightgbm_eval_metric
from supervised.algorithms.registry import (
    BINARY_CLASSIFICATION,
    MULTICLASS_CLASSIFICATION,
    REGRESSION,
    AlgorithmsRegistry,
)
from supervised.algorithms.xgboost import xgboost_eval_metric
from supervised.preprocessing.label_encoder import LabelEncoder
from supervised.preprocessing.preprocessing_categorical import PreprocessingCategorical
from supervised.tuner.hill_climbing import HillClimbing
from supervised.tuner.custom_parameters import algorithm_key, validate_custom_params
from supervised.tuner.preprocessing_tuner import PreprocessingTuner
from supervised.tuner.random_parameters import RandomParameters
from supervised.tuner.sdm_search import FAMILIES, VERSION as SDM_SEARCH_VERSION, configurations
from supervised.utils.config import LOG_LEVEL
from supervised.utils.metric import FBETA_METRICS
from supervised.utils.utils import dump_data, load_data

logger = logging.getLogger(__name__)
logger.setLevel(LOG_LEVEL)


class MljarTuner:

    def __init__(
        self,
        tuner_params,
        algorithms,
        ml_task,
        eval_metric,
        validation_strategy,
        explain_level,
        data_info,
        golden_features,
        features_selection,
        train_ensemble,
        stack_models,
        adjust_validation,
        boost_on_errors,
        kmeans_features,
        mix_encoding,
        optuna_time_budget,
        optuna_init_params,
        optuna_verbose,
        n_jobs,
        seed,
        fairness_metric=None,
        fairness_threshold=None,
        privileged_groups=[],
        underprivileged_groups=[],
        data_store=None,
        custom_params=None,
        feature_discovery=False,
    ):
        logger.debug("MljarTuner.__init__")
        self._data_store = data_store
        self._custom_params = validate_custom_params(custom_params, ml_task)
        self._weight_skip_reported = set()
        self._start_random_models = tuner_params.get("start_random_models", 5)
        self._hill_climbing_steps = tuner_params.get("hill_climbing_steps", 3)
        self._top_models_to_improve = tuner_params.get("top_models_to_improve", 3)
        self._algorithms = algorithms
        self._ml_task = ml_task
        self._validation_strategy = validation_strategy
        self._explain_level = explain_level
        self._data_info = data_info
        self._golden_features = golden_features
        self._feature_discovery = feature_discovery
        self._features_selection = features_selection
        self._train_ensemble = train_ensemble
        self._stack_models = stack_models
        self._adjust_validation = adjust_validation
        self._boost_on_errors = boost_on_errors
        self._kmeans_features = kmeans_features
        self._mix_encoding = mix_encoding
        self._optuna_time_budget = optuna_time_budget
        self._optuna_init_params = optuna_init_params
        self._optuna_verbose = optuna_verbose
        self._eval_metric = eval_metric
        self._n_jobs = n_jobs
        self._fairness_metric = fairness_metric
        self._fairness_threshold = fairness_threshold
        self._privileged_groups = privileged_groups
        self._underprivileged_groups = underprivileged_groups
        self._seed = seed
        self._unique_params_keys = []
        self._algorithm_early_stopping = None

    def _apply_categorical_strategies(self):
        if self._data_info is None:
            return []
        if self._data_info.get("columns_info") is None:
            return []

        strategies = []
        for k, v in self._data_info["columns_info"].items():

            if (
                PreprocessingCategorical.FEW_CATEGORIES in v
                and PreprocessingTuner.CATEGORICALS_MIX not in strategies
                and self._mix_encoding
            ):
                strategies += [PreprocessingTuner.CATEGORICALS_MIX]

            if len(strategies) == 1:  # disable loo encoding
                # cant add more
                # stop
                break

        return strategies

    def _can_apply_kmeans_features(self):
        if self._data_info is None:
            return False

        # are there any continous
        continous_cols = 0
        for k, v in self._data_info["columns_info"].items():
            if "categorical" not in v:
                continous_cols += 1

        # too little columns
        if continous_cols == 0:
            return False

        # too many columns
        if continous_cols > 300:
            return False

        # all good, can apply kmeans
        return True

    def _can_apply_golden_features(self):
        from supervised.preprocessing.goldenfeatures_recurrence import TFM_FAMILIES
        if not any(a not in (*TFM_FAMILIES, 'Baseline') for a in self._algorithms):
            return False
        if self._data_info is None:
            return False

        # are there any continous
        continous_cols = 0
        for k, v in self._data_info["columns_info"].items():
            if "categorical" not in v:
                continous_cols += 1

        # too little columns
        if continous_cols == 0:
            return False

        # all good, can apply golden features
        return True

    def steps(self):
        all_steps = []
        if self._adjust_validation:
            all_steps += ["adjust_validation"]

        all_steps += ["simple_algorithms", "default_algorithms"]

        if self._fairness_metric is not None:
            all_steps += ["unfairness_mitigation"]
            # up to 10 steps
            for i in range(10):
                all_steps += [f"unfairness_mitigation_update_{i+1}"]

        if self._start_random_models > 1:
            all_steps += ["not_so_random"]

        categorical_strategies = self._apply_categorical_strategies()
        if PreprocessingTuner.CATEGORICALS_MIX in categorical_strategies:
            all_steps += ["mix_encoding"]
        if self._golden_features and self._can_apply_golden_features():
            all_steps += ["golden_features"]
        if self._feature_discovery:
            all_steps += ["feature_discovery"]
        if self._kmeans_features and self._can_apply_kmeans_features():
            all_steps += ["kmeans_features"]
        if self._features_selection:
            all_steps += ["insert_random_feature"]
            all_steps += ["features_selection"]
        for i in range(self._hill_climbing_steps):
            all_steps += [f"hill_climbing_{i+1}"]
        if (
            self._boost_on_errors
            and self._fairness_metric is None
            and self._validation_strategy.get("validation_type", "") != "custom"
        ):
            # we can turn boost on errors only if there is not fairness optimization
            # boost on errors will not work for custom validation strategy
            # because we cant assure that we have all samples in out-of-folds predictions
            all_steps += ["boost_on_errors"]
        if self._train_ensemble:
            all_steps += ["ensemble"]
        if self._stack_models:
            all_steps += ["stack"]
            if self._train_ensemble:
                all_steps += ["ensemble_stacked"]
        return all_steps

    def get_model_name(self, model_type, models_cnt, special=""):
        return f"{models_cnt}_" + special + model_type.replace(" ", "")

    def filter_random_feature_model(self, models):
        return [m for m in models if "RandomFeature" not in m.get_name()]

    def generate_params(
        self, step, models, results_path, stacked_models, total_time_limit
    ):
        try:
            models_cnt = len(models)
            if step == "adjust_validation":
                return self.adjust_validation_params(models_cnt)
            elif step == "simple_algorithms":
                return self.simple_algorithms_params(models_cnt)
            elif step == "default_algorithms":
                return self.default_params(models_cnt)
            elif "fairness" in step:
                return self.fairness_optimization(models, results_path)
            elif step == "not_so_random":
                return self.get_not_so_random_params(models_cnt, models)
            elif step == "mix_encoding":
                return self.get_mix_categorical_strategy(models, total_time_limit)
            elif step == "golden_features":
                return self.get_golden_features_params(
                    models, results_path, total_time_limit
                )
            elif step == "kmeans_features":
                if not models:
                    return []
                return self.get_kmeans_features_params(
                    models, results_path, total_time_limit
                )
            elif step == "insert_random_feature":
                return self.get_params_to_insert_random_feature(
                    models, total_time_limit
                )
            elif step == "features_selection":
                return self.get_features_selection_params(
                    self.filter_random_feature_model(models),
                    results_path,
                    total_time_limit,
                )
            elif "hill_climbing" in step:
                candidates = self.get_hill_climbing_params(
                    self.filter_random_feature_model(models)
                )
                if self._algorithm_early_stopping is not None:
                    self._algorithm_early_stopping.filter_candidates(step, candidates)
                return candidates
            elif step == "boost_on_errors":
                return self.boost_params(models, results_path, total_time_limit)
            elif step == "ensemble":
                return [
                    {
                        "model_type": "ensemble",
                        "is_stacked": False,
                        "name": "Ensemble",
                        "status": "initialized",
                        "final_loss": None,
                        "train_time": None,
                    }
                ]
            elif step == "stack":
                return self.get_params_stack_models(stacked_models)
            elif step == "ensemble_stacked":
                # do we have stacked models?
                any_stacked = False
                for m in models:
                    if m._is_stacked:
                        any_stacked = True
                if not any_stacked:
                    return []

                return [
                    {
                        "model_type": "ensemble",
                        "is_stacked": True,
                        "name": "Ensemble_Stacked",
                        "status": "initialized",
                        "final_loss": None,
                        "train_time": None,
                    }
                ]

            # didnt find anything matching the step, return empty array
            return []
        except Exception as e:
            import traceback

            print(str(e), traceback.format_exc())
            return []

    def fairness_optimization_binary_classification(self, current_models, results_path):
        df_models, algorithms = self.df_models_algorithms(current_models)

        generated_params = []
        counts = {model_type: 0 for model_type in algorithms}

        # get sensitive features for all samples
        sensitive_features_path = os.path.join(results_path, "sensitive_features.data")
        sensitive_features = load_data(sensitive_features_path, store=self._data_store)

        # get target
        y_path = os.path.join(results_path, "y.data")
        target = np.array(load_data(y_path, store=self._data_store)["target"])

        # we operate here on full target data (for all samples)
        # we can't load preprocessed targets from other place
        # we need to perform preprocessing here
        if df_models.shape[0] > 0:
            target_preprocessing = (
                df_models["model"]
                .iloc[0]
                .params.get("preprocessing", {})
                .get("target_preprocessing", {})
            )
            if PreprocessingCategorical.CONVERT_INTEGER in target_preprocessing:
                cat_y = LabelEncoder(try_to_fit_numeric=True)
                cat_y.fit(target)
                target = cat_y.transform(target)

        sensitive_columns = list(sensitive_features.columns)

        for i in range(df_models.shape[0]):
            model_type = df_models["model_type"].iloc[i]

            if not self._supports_weights(model_type):
                continue

            if df_models["model_type"].iloc[i] in ["Baseline"]:
                # we dont optimize Baseline
                continue

            counts[model_type] += 1
            if counts[model_type] > 1:
                continue

            m = df_models["model"].iloc[i]

            if "ratio" in self._fairness_metric.lower():
                if m.get_worst_fairness() > self._fairness_threshold:
                    continue
            else:
                if m.get_worst_fairness() < self._fairness_threshold:
                    continue

            fo = m.get_fairness_optimization()
            fo_step = fo.get("step", 0)

            samples_weight = np.ones(sensitive_features.shape[0])

            fo = m.get_fairness_optimization()
            weights = fo.get("weights")
            for k, ws in weights.items():
                sensitive_values = k.split("@")
                ii = None
                for i, sv in enumerate(sensitive_values):
                    if ii is None:
                        ii = sensitive_features[sensitive_columns[i]] == sv
                    else:
                        ii &= sensitive_features[sensitive_columns[i]] == sv

                samples_weight[ii & (target == 0)] = max(ws[0], 0.01)
                samples_weight[ii & (target == 1)] = max(
                    ws[1], 0.01
                )  # weight cant be negative

            samples_weight = samples_weight * target.shape[0] / np.sum(samples_weight)

            sample_weight_path = os.path.join(
                results_path, m.get_type() + f"_fairness_sample_weight_{fo_step}.data"
            )
            dump_data(
                sample_weight_path,
                pd.DataFrame({"sample_weight": samples_weight}),
                store=self._data_store,
                checkpoint=True,
            )

            fo = m.get_fairness_optimization()
            fo["step"] = fo_step

            params = copy.deepcopy(m.params)
            params["fairness_optimization"] = fo

            params["validation_strategy"]["sample_weight_path"] = sample_weight_path
            params["injected_sample_weight"] = True
            if "SampleWeigthing" not in params["name"]:
                params["name"] += "_SampleWeigthing"
            if fo_step > 0:
                if "Update" in params["name"]:
                    n = params["name"].split("_")
                    params["name"] = "_".join(n[:-2])
                params["name"] += f"_Update_{fo_step}"

            params["status"] = "initialized"
            params["final_loss"] = None
            params["train_time"] = None
            params["data_type"] = "fairness"
            if "model_architecture_json" in params["learner"]:
                del params["learner"]["model_architecture_json"]
            if self._optuna_time_budget is not None:
                params["optuna_time_budget"] = self._optuna_time_budget
                params["optuna_init_params"] = self._optuna_init_params
                params["optuna_verbose"] = self._optuna_verbose

            unique_params_key = MljarTuner.get_params_key(params)

            if unique_params_key not in self._unique_params_keys:
                generated_params += [params]

        return generated_params

    def fairness_optimization_regression(self, current_models, results_path):
        df_models, algorithms = self.df_models_algorithms(current_models)

        generated_params = []
        counts = {model_type: 0 for model_type in algorithms}

        # get sensitive features for all samples
        sensitive_features_path = os.path.join(results_path, "sensitive_features.data")
        sensitive_features = load_data(sensitive_features_path, store=self._data_store)

        # get target
        y_path = os.path.join(results_path, "y.data")
        target = np.array(load_data(y_path, store=self._data_store)["target"])

        sensitive_columns = list(sensitive_features.columns)

        for i in range(df_models.shape[0]):
            model_type = df_models["model_type"].iloc[i]

            if not self._supports_weights(model_type):
                continue

            if df_models["model_type"].iloc[i] in ["Baseline"]:
                # we dont optimize Baseline
                continue

            counts[model_type] += 1

            m = df_models["model"].iloc[i]

            if "ratio" in self._fairness_metric.lower():
                if m.get_worst_fairness() > self._fairness_threshold:
                    continue
            else:
                if m.get_worst_fairness() < self._fairness_threshold:
                    continue

            fo = m.get_fairness_optimization()
            fo_step = fo.get("step", 0)

            samples_weight = np.ones(sensitive_features.shape[0])

            fo = m.get_fairness_optimization()
            weights = fo.get("weights")

            for k, ws in weights.items():
                sensitive_values = k.split("@")
                ii = None
                for i, sv in enumerate(sensitive_values):
                    if ii is None:
                        ii = sensitive_features[sensitive_columns[i]] == sv
                    else:
                        ii &= sensitive_features[sensitive_columns[i]] == sv

                samples_weight[ii] = max(ws, 0.01)

            samples_weight = samples_weight * target.shape[0] / np.sum(samples_weight)

            sample_weight_path = os.path.join(
                results_path, m.get_type() + f"_fairness_sample_weight_{fo_step}.data"
            )
            dump_data(
                sample_weight_path,
                pd.DataFrame({"sample_weight": samples_weight}),
                store=self._data_store,
                checkpoint=True,
            )

            fo = m.get_fairness_optimization()
            fo["step"] = fo_step

            params = copy.deepcopy(m.params)
            params["fairness_optimization"] = fo

            params["validation_strategy"]["sample_weight_path"] = sample_weight_path
            params["injected_sample_weight"] = True
            if "SampleWeigthing" not in params["name"]:
                params["name"] += "_SampleWeigthing"

            if fo_step > 0:
                if "Update" in params["name"]:
                    n = params["name"].split("_")
                    params["name"] = "_".join(n[:-2])
                params["name"] += f"_Update_{fo_step}"

            params["status"] = "initialized"
            params["final_loss"] = None
            params["train_time"] = None
            params["data_type"] = "fairness"
            if "model_architecture_json" in params["learner"]:
                del params["learner"]["model_architecture_json"]
            if self._optuna_time_budget is not None:
                params["optuna_time_budget"] = self._optuna_time_budget
                params["optuna_init_params"] = self._optuna_init_params
                params["optuna_verbose"] = self._optuna_verbose

            unique_params_key = MljarTuner.get_params_key(params)

            if unique_params_key not in self._unique_params_keys:
                generated_params += [params]

        return generated_params

    def fairness_optimization_multiclass_classification(
        self, current_models, results_path
    ):
        df_models, algorithms = self.df_models_algorithms(
            current_models
        )  # , sort_by_worst_fairness=True)

        generated_params = []
        counts = {model_type: 0 for model_type in algorithms}

        # get sensitive features for all samples
        sensitive_features_path = os.path.join(results_path, "sensitive_features.data")
        sensitive_features = load_data(sensitive_features_path, store=self._data_store)

        # get target
        y_path = os.path.join(results_path, "y.data")
        target = np.array(load_data(y_path, store=self._data_store)["target"])

        sensitive_columns = list(sensitive_features.columns)

        for i in range(df_models.shape[0]):
            model_type = df_models["model_type"].iloc[i]

            if not self._supports_weights(model_type):
                continue

            if df_models["model_type"].iloc[i] in ["Baseline"]:
                # we dont optimize Baseline
                continue

            counts[model_type] += 1

            m = df_models["model"].iloc[i]

            if "ratio" in self._fairness_metric.lower():
                if m.get_worst_fairness() > self._fairness_threshold:
                    continue
            else:
                if m.get_worst_fairness() < self._fairness_threshold:
                    continue

            fo = m.get_fairness_optimization()
            fo_step = fo.get("step", 0)

            samples_weight = np.ones(sensitive_features.shape[0])

            fo = m.get_fairness_optimization()
            weights = fo.get("weights")
            target_values = fo.get("target_values")

            for k, ws in weights.items():
                sensitive_values = k.split("@")
                ii = None
                for i, sv in enumerate(sensitive_values):
                    if ii is None:
                        ii = sensitive_features[sensitive_columns[i]] == sv
                    else:
                        ii &= sensitive_features[sensitive_columns[i]] == sv

                for j, t in enumerate(target_values):
                    samples_weight[ii & (target == t)] = max(ws[j], 0.01)

            samples_weight = samples_weight * target.shape[0] / np.sum(samples_weight)

            sample_weight_path = os.path.join(
                results_path, m.get_type() + f"_fairness_sample_weight_{fo_step}.data"
            )
            dump_data(
                sample_weight_path,
                pd.DataFrame({"sample_weight": samples_weight}),
                store=self._data_store,
                checkpoint=True,
            )

            fo = m.get_fairness_optimization()
            fo["step"] = fo_step

            params = copy.deepcopy(m.params)
            params["fairness_optimization"] = fo

            params["validation_strategy"]["sample_weight_path"] = sample_weight_path
            params["injected_sample_weight"] = True
            if "SampleWeigthing" not in params["name"]:
                params["name"] += "_SampleWeigthing"
            if fo_step > 0:
                if "Update" in params["name"]:
                    n = params["name"].split("_")
                    params["name"] = "_".join(n[:-2])
                params["name"] += f"_Update_{fo_step}"

            params["status"] = "initialized"
            params["final_loss"] = None
            params["train_time"] = None
            params["data_type"] = "fairness"
            if "model_architecture_json" in params["learner"]:
                del params["learner"]["model_architecture_json"]
            if self._optuna_time_budget is not None:
                params["optuna_time_budget"] = self._optuna_time_budget
                params["optuna_init_params"] = self._optuna_init_params
                params["optuna_verbose"] = self._optuna_verbose

            unique_params_key = MljarTuner.get_params_key(params)

            if unique_params_key not in self._unique_params_keys:
                generated_params += [params]

        return generated_params

    def fairness_optimization(self, current_models, results_path):
        if self._ml_task == BINARY_CLASSIFICATION:
            return self.fairness_optimization_binary_classification(
                current_models, results_path
            )
        if self._ml_task == REGRESSION:
            return self.fairness_optimization_regression(current_models, results_path)
        if self._ml_task == MULTICLASS_CLASSIFICATION:
            return self.fairness_optimization_multiclass_classification(
                current_models, results_path
            )
        return []

    def get_params_stack_models(self, stacked_models):
        if stacked_models is None or len(stacked_models) == 0:
            return []

        X_train_stacked_path = ""
        added_columns = []

        # model_types = ["Xgboost", "LightGBM", "CatBoost"]
        model_types = [
            "Xgboost",
            "LightGBM",
            "CatBoost",
            "Random Forest",
            "Extra Trees",
            "Neural Network",
            "RealMLP",
            "TabM",
        ]
        generated_params = {m: [] for m in model_types}
        types_score_order = []
        # resue old params
        for m in stacked_models:
            # TFMs remain stacking inputs, but are never trained on stacked data.
            if m.get_type() not in model_types:
                continue

            if m.get_type() not in types_score_order:
                types_score_order += [m.get_type()]

            # the below condition is only true for fair models
            if self._fairness_metric is None and m.params.get(
                "injected_sample_weight", False
            ):
                # dont use boost_on_errors model for stacking
                # there will be additional boost_on_errors step
                continue

            params = copy.deepcopy(m.params)

            params["validation_strategy"]["X_path"] = params["validation_strategy"][
                "X_path"
            ].replace("X.data", "X_stacked.data")

            params["name"] = params["name"] + "_Stacked"
            params["is_stacked"] = True
            params["status"] = "initialized"
            params["final_loss"] = None
            params["train_time"] = None
            params["data_type"] += "_stacked"
            if self._optuna_time_budget is not None:
                params["optuna_time_budget"] = self._optuna_time_budget
                params["optuna_init_params"] = self._optuna_init_params
                params["optuna_verbose"] = self._optuna_verbose

            if "model_architecture_json" in params["learner"]:
                # the new model will be created with wider input size
                del params["learner"]["model_architecture_json"]

            if self._ml_task == REGRESSION:
                # scale added predictions in regression if the target was scaled (in the case of NN)
                # this piece of code might not work, leave it as it is, because NN is not used for training with Stacked Data
                target_preprocessing = params["preprocessing"]["target_preprocessing"]
                scale = None
                if "scale_log_and_normal" in target_preprocessing:
                    scale = "scale_log_and_normal"
                elif "scale_normal" in target_preprocessing:
                    scale = "scale_normal"
                if scale is not None:
                    for col in added_columns:
                        params["preprocessing"]["columns_preprocessing"][col] = [scale]

            generated_params[m.get_type()] += [params]

        return_params = []
        for i in range(100):
            total = 0
            for m in types_score_order:
                if generated_params[m]:
                    return_params += [generated_params[m].pop(0)]
                total += len(generated_params[m])
            if total == 0:
                break

        return return_params

    def adjust_validation_params(self, models_cnt):
        generated_params = []
        for model_type in ["Decision Tree"]:
            models_to_check = 1

            logger.info(f"Generate parameters for {model_type} (#{models_cnt + 1})")
            params = self._get_model_params(model_type, seed=1)
            if params is None:
                continue

            params["name"] = self.get_model_name(model_type, models_cnt + 1)
            params["status"] = "initialized"
            params["final_loss"] = None
            params["train_time"] = None
            params["data_type"] = "original"

            unique_params_key = MljarTuner.get_params_key(params)
            if unique_params_key not in self._unique_params_keys:
                generated_params += [params]
                models_cnt += 1
        return generated_params

    def simple_algorithms_params(self, models_cnt):
        generated_params = []
        for model_type in ["Baseline", "Decision Tree", "Linear"]:
            if model_type not in self._algorithms:
                continue
            models_to_check = 1
            if model_type == "Decision Tree":
                models_to_check = min(3, self._start_random_models)
            for i in range(models_to_check):
                logger.info(f"Generate parameters for {model_type} (#{models_cnt + 1})")
                params = self._get_model_params(model_type, seed=i + 1)
                if params is None:
                    continue

                params["name"] = self.get_model_name(model_type, models_cnt + 1)
                params["status"] = "initialized"
                params["final_loss"] = None
                params["train_time"] = None
                params["data_type"] = "original"

                unique_params_key = MljarTuner.get_params_key(params)
                if unique_params_key not in self._unique_params_keys:
                    generated_params += [params]
                    models_cnt += 1
        return generated_params

    def skip_if_rows_cols_limit(self, model_type):
        max_rows_limit = AlgorithmsRegistry.get_max_rows_limit(
            self._ml_task, model_type
        )
        max_cols_limit = AlgorithmsRegistry.get_max_cols_limit(
            self._ml_task, model_type
        )

        if max_rows_limit is not None:
            if self._data_info["rows"] > max_rows_limit:
                return True
        if max_cols_limit is not None:
            if self._data_info["cols"] > max_cols_limit:
                return True

        return False

    def default_algorithms(self):
        """Eligible default-model order, without generating or sampling parameters."""
        # Evaluate foundation models before expensive CV candidates consume the stage budget.
        return [model_type for model_type in [
            "Kumo",
            "TabICLv2",
            "LightGBM",
            "Xgboost",
            "Neural Network",
            "RealMLP",
            "TabM",
            "CatBoost",
            "Random Forest",
            "Extra Trees",
            "Nearest Neighbors",
        ] if model_type in self._algorithms and not self.skip_if_rows_cols_limit(model_type)]

    def default_params(self, models_cnt):
        generated_params = []
        for model_type in self.default_algorithms():
            logger.info(f"Get default parameters for {model_type} (#{models_cnt + 1})")
            params = self._get_model_params(
                model_type, seed=models_cnt + 1, params_type="default"
            )
            if params is None:
                continue
            special = "Default_" if self._optuna_time_budget is None else "Optuna_"
            params["name"] = self.get_model_name(
                model_type, models_cnt + 1, special=special
            )
            params["status"] = "initialized"
            params["final_loss"] = None
            params["train_time"] = None
            params["data_type"] = "original"
            if self._optuna_time_budget is not None:
                params["optuna_time_budget"] = self._optuna_time_budget
                params["optuna_init_params"] = self._optuna_init_params
                params["optuna_verbose"] = self._optuna_verbose

            unique_params_key = MljarTuner.get_params_key(params)
            if unique_params_key not in self._unique_params_keys:
                generated_params += [params]
                models_cnt += 1

        return generated_params

    def get_fairness_sample_weight(self, current_models, model_type):
        try:
            df_models, algorithms = self.df_models_algorithms(current_models)
            # df_models are sorted based on fairness metric
            df_models = df_models[df_models.model_type == model_type]

            if df_models.shape[0]:
                m = df_models["model"].iloc[0]
                swp = m.params["validation_strategy"]["sample_weight_path"]

                name_suffix = "_SampleWeigthing"
                name = m.params["name"]
                if "Update" in name:
                    words = name.split("_")
                    i = words.index("Update")
                    name_suffix += f"_Update_{words[i+1]}"

                return swp, name_suffix
        except Exception:
            pass
        return None, None

    def get_not_so_random_params(self, models_cnt, current_models):
        model_types = [
            "Xgboost",
            "LightGBM",
            "CatBoost",
            "Random Forest",
            "Extra Trees",
            "Neural Network",
            "RealMLP",
            "TabM",
            "Kumo",
            "TabICLv2",
            "Nearest Neighbors",
        ]

        generated_params = {m: [] for m in model_types}
        seen = set(self._unique_params_keys)

        for model_type in model_types:
            if model_type not in self._algorithms:
                continue

            if self.skip_if_rows_cols_limit(model_type):
                continue
            if model_type in FAMILIES:
                overrides = self._custom_params.get(algorithm_key(model_type), {})
                # First configuration belongs to the default stage, even if it
                # was rejected there. Do not retry it or reset its budget.
                for config in configurations(model_type, overrides)[1:]:
                    params = self._get_model_params(model_type, seed=self._seed, params_type="default")
                    if params is None:
                        continue
                    params["learner"].update(config)
                    params.update(name=self.get_model_name(model_type, models_cnt + 1),
                                  status="initialized", final_loss=None, train_time=None,
                                  data_type="original")
                    key = self.get_params_key(params)
                    if key not in seen:
                        seen.add(key)
                        generated_params[model_type].append(params)
                        models_cnt += 1
                continue
            # minus 1 because already have 1 default
            for i in range(self._start_random_models - 1):
                logger.info(
                    f"Generate not-so-random parameters for {model_type} (#{models_cnt+1})"
                )
                params = self._get_model_params(model_type, seed=i + 1)
                if params is None:
                    continue

                params["name"] = self.get_model_name(model_type, models_cnt + 1)
                params["status"] = "initialized"
                params["final_loss"] = None
                params["train_time"] = None
                params["data_type"] = "original"
                if self._optuna_time_budget is not None:
                    params["optuna_time_budget"] = self._optuna_time_budget
                    params["optuna_init_params"] = self._optuna_init_params
                    params["optuna_verbose"] = self._optuna_verbose

                if self._fairness_metric is not None:
                    swp, name_suffix = self.get_fairness_sample_weight(
                        current_models, model_type
                    )
                    if swp is not None:
                        params["validation_strategy"]["sample_weight_path"] = swp
                        params["injected_sample_weight"] = True
                    if name_suffix is not None:
                        params["name"] += name_suffix

                unique_params_key = MljarTuner.get_params_key(params)
                if unique_params_key not in self._unique_params_keys:
                    generated_params[model_type] += [params]
                    models_cnt += 1

        """
        return_params = []
        for i in range(100):
            total = 0
            for m in ["Xgboost", "LightGBM", "CatBoost"]:
                if generated_params[m]:
                    return_params += [generated_params[m].pop(0)]
                total += len(generated_params[m])
            if total == 0:
                break

        rest_params = []
        for m in [
            "Random Forest",
            "Extra Trees",
            "Neural Network",
            "RealMLP",
            "TabM",
            "Kumo",
            "TabICLv2",
            "Nearest Neighbors",
        ]:
            rest_params += generated_params[m]
        if rest_params:
            np.random.shuffle(rest_params)
            return_params += rest_params
        """
        return_params = []
        for i in range(100):
            total = 0
            for m in [
                "Kumo",
                "TabICLv2",
                "LightGBM",
                "Xgboost",
                "Random Forest",
                "Extra Trees",
                "Neural Network",
                "RealMLP",
                "TabM",
                "CatBoost",
                "Nearest Neighbors",
            ]:
                if generated_params[m]:
                    return_params += [generated_params[m].pop(0)]
                total += len(generated_params[m])
            if total == 0:
                break

        if self._algorithm_early_stopping is not None:
            self._algorithm_early_stopping.filter_candidates("not_so_random", return_params)
        return return_params

    def get_hill_climbing_params(self, current_models):
        df_models, algorithms = self.df_models_algorithms(current_models)
        generated_params = []
        counts = {model_type: 0 for model_type in algorithms}
        seen_keys = set(self._unique_params_keys)

        for i in range(df_models.shape[0]):
            model_type = df_models["model_type"].iloc[i]
            if model_type in FAMILIES:
                continue  # The fixed sweep is the only SDM parameter search.
            counts[model_type] += 1
            if counts[model_type] > self._top_models_to_improve:
                continue

            m = df_models["model"].iloc[i]

            candidates = list(
                HillClimbing.get(
                    m.params.get("learner"), self._ml_task, len(current_models) + self._seed
                )
            )
            overrides = self._custom_params.get(algorithm_key(model_type), {})

            for p in candidates:
                model_indices = [
                    int(m.get_name().split("_")[0]) for m in current_models
                ]
                model_max_index = np.max(model_indices)

                logger.info(
                    "Hill climbing step, for model #{0}".format(model_max_index + 1)
                )
                if p is not None:
                    p.update(overrides)
                    unique_params_key = MljarTuner.get_params_key(
                        dict(m.params, learner=p)
                    )
                    if unique_params_key in seen_keys:
                        continue
                    seen_keys.add(unique_params_key)
                    all_params = copy.deepcopy(m.params)
                    all_params["learner"] = p

                    all_params["name"] = self.get_model_name(
                        all_params["learner"]["model_type"],
                        model_max_index + 1 + len(generated_params),
                    )
                    if "SampleWeigthing" in m.get_name():
                        all_params["name"] += "_SampleWeigthing"
                        n = m.get_name().split("_")
                        if "Update" in n:
                            i = n.index("Update")
                            all_params["name"] += f"_Update_{n[i+1]}"

                    if "golden_features" in all_params["preprocessing"]:
                        all_params["name"] += "_GoldenFeatures"
                    shared = all_params["preprocessing"].get("shared_nested_features")
                    if shared:
                        if shared["formulas"]:
                            all_params["name"] += "_GoldenFeatures"
                        if shared.get("retained") is not None:
                            all_params["name"] += "_SelectedFeatures"
                    if "feature_discovery" in all_params["preprocessing"]:
                        profile = all_params["preprocessing"]["feature_discovery"]["feature_set"]
                        all_params["name"] += f"_FeatureDiscovery_{profile.title()}"
                    if "drop_features" in all_params["preprocessing"] and len(
                        all_params["preprocessing"]["drop_features"]
                    ):
                        all_params["name"] += "_SelectedFeatures"
                    all_params["status"] = "initialized"
                    all_params["final_loss"] = None
                    all_params["train_time"] = None
                    generated_params += [all_params]

        # The orchestrator supplies the actual stage for persisted decisions.
        return generated_params

    def get_all_int_categorical_strategy(self, current_models, total_time_limit):
        return self.get_categorical_strategy(
            current_models, PreprocessingTuner.CATEGORICALS_ALL_INT, total_time_limit
        )

    def get_mix_categorical_strategy(self, current_models, total_time_limit):
        return self.get_categorical_strategy(
            current_models, PreprocessingTuner.CATEGORICALS_MIX, total_time_limit
        )

    def get_categorical_strategy(self, current_models, strategy, total_time_limit):
        model_selection_time_limit = (
            None if total_time_limit is None else 0.1 * total_time_limit
        )
        df_models, algorithms = self.df_models_algorithms(
            current_models, time_limit=model_selection_time_limit
        )
        generated_params = []
        for m_type in algorithms:
            # try to add categorical strategy only for below algorithms
            if m_type not in [
                "Xgboost",
                # "LightGBM", # use built-in categoricals (but need to int encode)
                "Neural Network",
                # "Random Forest",
                # "Extra Trees",
            ]:
                continue
            models = df_models[df_models.model_type == m_type]["model"]

            for i in range(min(1, len(models))):
                m = models.iloc[i]

                params = copy.deepcopy(m.params)
                cols_preprocessing = params["preprocessing"]["columns_preprocessing"]
                required_preprocessing = AlgorithmsRegistry.registry[self._ml_task][
                    m_type
                ]["required_preprocessing"]
                refreshed_columns = PreprocessingTuner.get(
                    required_preprocessing,
                    self._data_info,
                    self._ml_task,
                    categorical_strategy=strategy,
                )["columns_preprocessing"]

                for col, preproc in params["preprocessing"][
                    "columns_preprocessing"
                ].items():
                    if any("categorical" in step for step in preproc):
                        # Recompute encoding and dependent scaling together,
                        # preserving other columns and target preprocessing.
                        cols_preprocessing[col] = refreshed_columns[col]

                params["preprocessing"]["columns_preprocessing"] = cols_preprocessing
                # if there is already a name of categorical strategy in the name
                # please remove it to avoid confusion (I hope!)
                for st in [
                    PreprocessingTuner.CATEGORICALS_ALL_INT,
                    PreprocessingTuner.CATEGORICALS_MIX,
                ]:
                    params["name"] = params["name"].replace("_" + st, "")
                params["name"] += f"_{strategy}"
                params["status"] = "initialized"
                params["final_loss"] = None
                params["train_time"] = None
                params["data_type"] = params.get("data_type", "") + "_" + strategy
                if self._optuna_time_budget is not None:
                    params["optuna_time_budget"] = self._optuna_time_budget
                    params["optuna_init_params"] = self._optuna_init_params
                    params["optuna_verbose"] = self._optuna_verbose

                if "model_architecture_json" in params["learner"]:
                    del params["learner"]["model_architecture_json"]
                unique_params_key = MljarTuner.get_params_key(params)
                if unique_params_key not in self._unique_params_keys:
                    generated_params += [params]
        return generated_params

    def df_models_algorithms(
        self,
        current_models,
        time_limit=None,
        exclude_golden=False,
        sort_by_worst_fairness=False,
    ):
        scores = [m.get_final_loss() for m in current_models]
        model_types = [m.get_type() for m in current_models]
        names = [m.get_name() for m in current_models]
        train_times = [m.get_train_time() for m in current_models]

        df_models = pd.DataFrame(
            {
                "model": current_models,
                "score": scores,
                "model_type": model_types,
                "name": names,
                "train_time": train_times,
            }
        )
        if self._fairness_metric is not None:
            worst_fairness = [m.get_worst_fairness() for m in current_models]
            df_models["worst_fairness"] = worst_fairness
            best_fairness = [m.get_best_fairness() for m in current_models]
            df_models["best_fairness"] = best_fairness

        if time_limit is not None:
            df_models = df_models[df_models.train_time < time_limit]
            df_models.reset_index(drop=True, inplace=True)

        if exclude_golden:
            # An empty apply result can have a non-boolean dtype. Keep this
            # a row mask so filtering never drops the DataFrame's columns.
            ii = df_models["name"].apply(lambda x: "GoldenFeatures" in x).astype(bool)
            df_models = df_models[~ii]
            df_models.reset_index(drop=True, inplace=True)

        df_models.sort_values(by="score", ascending=True, inplace=True)

        if self._fairness_metric is not None:
            sort_by_worst_fairness = True

            ascending = True
            if "ratio" in self._fairness_metric.lower():
                ascending = False
            if sort_by_worst_fairness:
                df_models.sort_values(
                    by="worst_fairness", ascending=ascending, inplace=True
                )
            else:
                df_models.sort_values(
                    by="best_fairness", ascending=ascending, inplace=True
                )

        model_types = list(df_models.model_type)
        u, idx = np.unique(model_types, return_index=True)
        algorithms = u[np.argsort(idx)]

        return df_models, algorithms

    def feature_discovery_parents(self, models, max_train_time=None):
        eligible = [
            m
            for m in models
            if m.get_type() not in ("Ensemble", "Baseline")
            and not m._is_stacked
            and m.get_final_loss() is not None
            and np.isfinite(m.get_final_loss())
            and "RandomFeature" not in m.get_name()
            and "feature_discovery" not in m.params["preprocessing"]
        ]
        if not eligible:
            return []
        ranked, _ = self.df_models_algorithms(eligible)
        if max_train_time is not None:
            train_times = pd.to_numeric(ranked["train_time"], errors="coerce")
            ranked = ranked[
                np.isfinite(train_times)
                & (train_times >= 0)
                & (train_times <= max_train_time)
            ]
        limit = min(3, self._top_models_to_improve or 3)
        return list(ranked["model"].iloc[:limit])

    def get_feature_discovery_params(self, models, parents, discoveries):
        candidates = []
        max_index = max(
            (
                int(m.get_name().split("_")[0])
                for m in models
                if m.get_name().split("_")[0].isdigit()
            ),
            default=0,
        )
        seen = set(self._unique_params_keys)
        for position in range(3):
            for parent in parents:
                discovery = discoveries.get(parent.get_name())
                if discovery is None or position >= len(discovery["profiles"]):
                    continue
                profile = discovery["profiles"][position]
                params = copy.deepcopy(parent.params)
                params["learner"] = copy.deepcopy(
                    getattr(parent, "learner_params", params["learner"])
                )
                model_type = params["learner"]["model_type"]
                config = copy.deepcopy(discovery)
                config.update(
                    {
                        "feature_set": profile,
                        "parent_model": parent.get_name(),
                        "scale": "scale"
                        in AlgorithmsRegistry.registry[self._ml_task][model_type][
                            "required_preprocessing"
                        ],
                    }
                )
                params["preprocessing"]["feature_discovery"] = config
                suffix = parent.get_name().split("_", 1)[-1]
                params.update(
                    {
                        "name": f"{max_index + len(candidates) + 1}_{suffix}_FeatureDiscovery_{profile.title()}",
                        "status": "initialized",
                        "final_loss": None,
                        "train_time": None,
                        "data_type": params.get("data_type", "")
                        + f"_feature_discovery_{profile}",
                        "feature_discovery_expected_time": parent.get_train_time(),
                    }
                )
                # These are trials of the parent's chosen configuration, not new Optuna studies.
                params.pop("optuna_time_budget", None)
                params["learner"].pop("model_architecture_json", None)
                key_params = copy.deepcopy(params)
                key_params["preprocessing"]["feature_discovery"].pop(
                    "parent_model", None
                )
                key = self.get_params_key(key_params)
                if key not in seen:
                    candidates.append(params)
                    seen.add(key)
        return candidates

    def get_golden_features_params(
        self, current_models, results_path, total_time_limit
    ):
        model_selection_time_limit = (
            None if total_time_limit is None else 0.1 * total_time_limit
        )
        df_models, algorithms = self.df_models_algorithms(
            current_models, time_limit=model_selection_time_limit
        )

        from supervised.preprocessing.goldenfeatures_recurrence import TFM_FAMILIES
        df_models = df_models[~df_models['model_type'].isin((*TFM_FAMILIES, 'Baseline', 'Ensemble'))]

        generated_params = []
        for i in range(min(3, df_models.shape[0])):
            m = df_models["model"].iloc[i]

            params = copy.deepcopy(m.params)
            params["preprocessing"]["golden_features"] = {
                "results_path": results_path,
                "ml_task": self._ml_task,
                "n_jobs": self._n_jobs,
            }
            if (
                self._golden_features is not None
                and not isinstance(self._golden_features, bool)
                and isinstance(self._golden_features, int)
            ):
                params["preprocessing"]["golden_features"][
                    "features_count"
                ] = self._golden_features

            params["name"] += "_GoldenFeatures"
            params["status"] = "initialized"
            params["final_loss"] = None
            params["train_time"] = None
            params["data_type"] = params.get("data_type", "") + "_golden_features"
            if self._optuna_time_budget is not None:
                params["optuna_time_budget"] = self._optuna_time_budget
                params["optuna_init_params"] = self._optuna_init_params
                params["optuna_verbose"] = self._optuna_verbose

            if "model_architecture_json" in params["learner"]:
                del params["learner"]["model_architecture_json"]
            unique_params_key = MljarTuner.get_params_key(params)
            if unique_params_key not in self._unique_params_keys:
                generated_params += [params]
        return generated_params

    def get_kmeans_features_params(
        self, current_models, results_path, total_time_limit
    ):
        model_selection_time_limit = (
            None if total_time_limit is None else 0.1 * total_time_limit
        )
        df_models, algorithms = self.df_models_algorithms(
            current_models, time_limit=model_selection_time_limit, exclude_golden=True
        )

        generated_params = []
        for i in range(min(3, df_models.shape[0])):
            m = df_models["model"].iloc[i]

            params = copy.deepcopy(m.params)
            params["preprocessing"]["kmeans_features"] = {"results_path": results_path}
            params["name"] += "_KMeansFeatures"
            params["status"] = "initialized"
            params["final_loss"] = None
            params["train_time"] = None
            params["data_type"] = params.get("data_type", "") + "_kmeans_features"
            if self._optuna_time_budget is not None:
                params["optuna_time_budget"] = self._optuna_time_budget
                params["optuna_init_params"] = self._optuna_init_params
                params["optuna_verbose"] = self._optuna_verbose

            if "model_architecture_json" in params["learner"]:
                del params["learner"]["model_architecture_json"]
            unique_params_key = MljarTuner.get_params_key(params)
            if unique_params_key not in self._unique_params_keys:
                generated_params += [params]
        return generated_params

    def time_features_selection(self, current_models, total_time_limit):
        model_selection_time_limit = (
            None if total_time_limit is None else 0.1 * total_time_limit
        )
        df_models, algorithms = self.df_models_algorithms(
            current_models, time_limit=model_selection_time_limit
        )

        time_needed = 0
        for m_type in algorithms:
            if m_type not in [
                "Xgboost",
                "LightGBM",
                "CatBoost",
                "Neural Network",
                "RealMLP",
                "TabM",
                "Kumo",
                "TabICLv2",
                "Random Forest",
                "Extra Trees",
            ]:
                continue
            models = df_models[df_models.model_type == m_type]["model"]

            for i in range(min(1, len(models))):
                m = models.iloc[i]
                if time_needed == 0:
                    # best model will be used two times
                    # one for insert random feature
                    # one for selected features
                    time_needed += 2.0 * m.get_train_time()
                else:
                    time_needed += m.get_train_time()

        return time_needed

    def get_params_to_insert_random_feature(self, current_models, total_time_limit):
        time_needed = self.time_features_selection(current_models, total_time_limit)

        if total_time_limit is not None and time_needed > 0.1 * total_time_limit:
            print("Not enough time to perform features selection. Skip")
            print(
                "Time needed for features selection ~", np.round(time_needed), "seconds"
            )
            print(
                f"Please increase total_time_limit to at least ({int(np.round(10.0*time_needed))+60} seconds) to have features selection"
            )
            return None

        model_selection_time_limit = (
            None if total_time_limit is None else 0.1 * total_time_limit
        )
        df_models, algorithms = self.df_models_algorithms(
            current_models, time_limit=model_selection_time_limit
        )
        if df_models.shape[0] == 0:
            return None

        m = df_models.iloc[0]["model"]

        params = copy.deepcopy(m.params)
        params["preprocessing"]["add_random_feature"] = True
        params["name"] += "_RandomFeature"
        params["status"] = "initialized"
        params["final_loss"] = None
        params["train_time"] = None
        params["explain_level"] = 1
        if "model_architecture_json" in params["learner"]:
            del params["learner"]["model_architecture_json"]
        if self._optuna_time_budget is not None:
            # dont tune algorithm with random feature inserted
            # algorithm will be tuned after feature selection
            params["optuna_time_budget"] = None
            params["optuna_init_params"] = {}

        unique_params_key = MljarTuner.get_params_key(params)
        if unique_params_key not in self._unique_params_keys:
            return [params]
        return None

    def get_features_selection_params(
        self, current_models, results_path, total_time_limit
    ):
        fname = os.path.join(results_path, "drop_features.json")
        if not os.path.exists(fname):
            return None

        drop_features = json.load(open(fname, "r"))
        # Shared selection is limited to original columns. Never interpret
        # legacy discovery positions (or another generator's hashes) as inputs.
        from supervised.preprocessing.feature_identity import generated_column
        original_columns = set((self._data_info or {}).get("columns_info", {}))
        drop_features = [c for c in drop_features
                         if not generated_column(c) and (c == "random_feature" or c in original_columns)]
        print("Drop features", drop_features)

        # in case of droping only one feature (random_feature)
        # skip this step
        if len(drop_features) <= 1:
            return None

        model_selection_time_limit = (
            None if total_time_limit is None else 0.1 * total_time_limit
        )
        df_models, algorithms = self.df_models_algorithms(
            current_models, time_limit=model_selection_time_limit
        )

        generated_params = []
        for m_type in algorithms:
            # try to do features selection only for below algorithms
            if m_type not in [
                "Xgboost",
                "LightGBM",
                "CatBoost",
                "Neural Network",
                "RealMLP",
                "TabM",
                "Kumo",
                "TabICLv2",
                "Random Forest",
                "Extra Trees",
            ]:
                continue
            models = df_models[df_models.model_type == m_type]["model"]

            for i in range(min(1, len(models))):
                m = models.iloc[i]

                params = copy.deepcopy(m.params)
                params["preprocessing"]["drop_features"] = drop_features
                params["name"] += "_SelectedFeatures"
                params["status"] = "initialized"
                params["final_loss"] = None
                params["train_time"] = None
                params["data_type"] = (
                    params.get("data_type", "") + "_features_selection"
                )
                if self._optuna_time_budget is not None:
                    params["optuna_time_budget"] = self._optuna_time_budget
                    params["optuna_init_params"] = self._optuna_init_params
                    params["optuna_verbose"] = self._optuna_verbose

                if "model_architecture_json" in params["learner"]:
                    del params["learner"]["model_architecture_json"]
                unique_params_key = MljarTuner.get_params_key(params)
                if unique_params_key not in self._unique_params_keys:
                    generated_params += [params]
        return generated_params

    def _get_model_params(self, model_type, seed, params_type="random"):
        if self._data_info.get('is_sample_weighted', False) and not self._supports_weights(model_type):
            return None
        model_info = AlgorithmsRegistry.registry[self._ml_task][model_type]

        model_params = None
        if model_type in FAMILIES:
            model_params = copy.deepcopy(model_info["default_params"])
            model_params.update(configurations(
                model_type, self._custom_params.get(algorithm_key(model_type), {})
            )[0])
            model_params["seed"] = self._seed
        elif params_type == "default":
            model_params = copy.deepcopy(model_info["default_params"])
            model_params["seed"] = seed

        else:
            search_params = model_info["params"]
            model_params = RandomParameters.get(search_params, seed + self._seed)
        if model_params is None:
            return None

        model_params.update(self._custom_params.get(algorithm_key(model_type), {}))
        if model_type in ['RealMLP', 'TabM', 'Kumo', 'TabICLv2']:
            model_params['eval_metric_name'] = self._eval_metric

        # set eval metric
        if model_info["class"].algorithm_short_name == "Xgboost":
            model_params["eval_metric"] = xgboost_eval_metric(
                self._ml_task, self._eval_metric
            )
        if model_info["class"].algorithm_short_name == "LightGBM":
            metric, custom_metric = lightgbm_eval_metric(
                self._ml_task, self._eval_metric
            )
            model_params["metric"] = metric
            model_params["custom_eval_metric_name"] = custom_metric
        if model_info["class"].algorithm_short_name == "CatBoost":
            if self._eval_metric in ("f1_micro", "f1_macro", "f1_weighted") or (
                self._eval_metric in FBETA_METRICS
            ):
                model_params["eval_metric_name"] = self._eval_metric
            model_params["eval_metric"] = catboost_eval_metric(
                self._ml_task, self._eval_metric
            )
        elif model_info["class"].algorithm_short_name in [
            "Random Forest",
            "Extra Trees",
        ]:
            model_params["eval_metric_name"] = self._eval_metric
            model_params["ml_task"] = self._ml_task

        required_preprocessing = model_info["required_preprocessing"]
        model_additional = model_info["additional"]
        preprocessing_params = PreprocessingTuner.get(
            required_preprocessing, self._data_info, self._ml_task
        )

        model_params = {
            "custom_params": copy.deepcopy(self._custom_params.get(algorithm_key(model_type), {})),
            "additional": model_additional,
            "preprocessing": preprocessing_params,
            "validation_strategy": self._validation_strategy,
            "learner": {
                "model_type": model_info["class"].algorithm_short_name,
                "ml_task": self._ml_task,
                "n_jobs": self._n_jobs,
                **model_params,
            },
            "automl_random_state": self._seed,
        }

        if self._data_info.get("num_class") is not None:
            model_params["learner"]["num_class"] = self._data_info.get("num_class")

        model_params["ml_task"] = self._ml_task
        model_params["explain_level"] = self._explain_level

        if self._fairness_metric is not None:
            model_params["fairness_metric"] = self._fairness_metric
            model_params["fairness_threshold"] = self._fairness_threshold
            model_params["privileged_groups"] = self._privileged_groups
            model_params["underprivileged_groups"] = self._underprivileged_groups

        if model_type in FAMILIES:
            model_params["sdm_search"] = SDM_SEARCH_VERSION
        return model_params

    def _supports_weights(self, model_type):
        supported = AlgorithmsRegistry.supports_sample_weight(self._ml_task, model_type)
        if not supported:
            # Expected scheduling decision; retain it for the Markdown report.
            self._weight_skip_reported.add(model_type)
        return supported

    @staticmethod
    def get_params_key(params):
        key = "key_"
        for main_key in ["preprocessing", "learner", "validation_strategy"]:
            key += "_" + main_key
            for k in sorted(params[main_key]):
                if k in ["seed", "explain_level"]:
                    continue
                key += "_{}_{}".format(k, params[main_key][k])
        return key

    def add_key(self, model):
        if model.get_type() != "Ensemble":
            key = MljarTuner.get_params_key(model.params)
            self._unique_params_keys += [key]

    def boost_params(self, current_models, results_path, total_time_limit):
        model_selection_time_limit = (
            None if total_time_limit is None else 0.1 * total_time_limit
        )
        df_models, algorithms = self.df_models_algorithms(
            current_models, time_limit=model_selection_time_limit
        )
        best_model = None
        for i in range(df_models.shape[0]):
            if df_models["model_type"].iloc[i] in [
                "Ensemble",
                "Neural Network",
                "Nearest Neighbors",
            ]:
                continue
            if not self._supports_weights(df_models["model_type"].iloc[i]):
                continue
            if "RandomFeature" in df_models["model"].iloc[i].get_name():
                continue
            best_model = df_models["model"].iloc[i]
            break
        if best_model is None:
            return []

        # load predictions
        oof = best_model.get_out_of_folds()

        predictions = oof[[c for c in oof.columns if c.startswith("prediction")]]
        y = oof["target"]

        if self._ml_task == MULTICLASS_CLASSIFICATION:
            oh = OneHotEncoder(sparse_output=False)
            y_encoded = oh.fit_transform(np.array(y).reshape(-1, 1))
            residua = np.sum(
                np.abs(np.array(y_encoded) - np.array(predictions)), axis=1
            )
        else:
            residua = np.abs(np.array(y) - np.array(predictions).ravel())

        df_preds = pd.DataFrame(
            {"res": residua, "lp": range(residua.shape[0]), "target": np.array(y)}
        )

        df_preds = df_preds.sort_values(by="res", ascending=True)
        df_preds["order"] = range(residua.shape[0])
        df_preds["order"] = (df_preds["order"]) / residua.shape[0] / 5.0 + 0.9
        df_preds = df_preds.sort_values(by="lp", ascending=True)

        sample_weight_path = os.path.join(
            results_path, best_model.get_name() + "_sample_weight.data"
        )
        dump_data(
            sample_weight_path,
            pd.DataFrame({"sample_weight": df_preds["order"]}),
            store=self._data_store,
            checkpoint=True,
        )

        generated_params = []

        params = copy.deepcopy(best_model.params)

        params["validation_strategy"]["sample_weight_path"] = sample_weight_path
        params["injected_sample_weight"] = True
        params["name"] += "_BoostOnErrors"
        params["status"] = "initialized"
        params["final_loss"] = None
        params["train_time"] = None
        params["data_type"] = "boost_on_error"
        if "model_architecture_json" in params["learner"]:
            del params["learner"]["model_architecture_json"]
        if self._optuna_time_budget is not None:
            params["optuna_time_budget"] = self._optuna_time_budget
            params["optuna_init_params"] = self._optuna_init_params
            params["optuna_verbose"] = self._optuna_verbose

        unique_params_key = MljarTuner.get_params_key(params)

        if unique_params_key not in self._unique_params_keys:
            generated_params += [params]

        return generated_params
