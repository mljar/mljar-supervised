import logging

import matplotlib

import warnings

warnings.filterwarnings("ignore", message=".*The 'nopython' keyword.*")

from collections.abc import Iterable

# libraries for type hints
from typing import List, Optional, Union

import numpy
import pandas
from typing_extensions import (
    Literal,
)  # typing_extensions is used for using Literal from python 3.7

from supervised.base_automl import BaseAutoML
from supervised.utils.config import LOG_LEVEL

logging.basicConfig(
    format="%(asctime)s %(name)s %(levelname)s %(message)s", level=logging.ERROR
)
logger = logging.getLogger(__name__)
logger.setLevel(LOG_LEVEL)


class AutoML(BaseAutoML):

    """
    Automated Machine Learning for supervised tasks (binary classification, multiclass classification, regression).
    """

    def __init__(
        self,
        results_path: Optional[str] = None,
        total_time_limit: int = 60 * 60,
        mode: Literal["Explain", "Perform", "Compete", "Optuna"] = "Explain",
        ml_task: Literal[
            "auto", "binary_classification", "multiclass_classification", "regression"
        ] = "auto",
        model_time_limit: Optional[int] = None,
        algorithms: Union[
            Literal["auto"],
            List[
                Literal[
                    "Baseline",
                    "Linear",
                    "Decision Tree",
                    "Random Forest",
                    "Extra Trees",
                    "LightGBM",
                    "Xgboost",
                    "CatBoost",
                    "Neural Network",
                    "RealMLP",
                    "TabM",
                    "Kumo",
                    "TabICLv2",
                    "Nearest Neighbors",
                ]
            ],
        ] = "auto",
        train_ensemble: bool = True,
        stack_models: Union[Literal["auto"], bool] = "auto",
        eval_metric: str = "auto",
        validation_strategy: Union[Literal["auto"], dict] = "auto",
        explain_level: Union[Literal["auto"], Literal[0, 1, 2]] = "auto",
        golden_features: Union[Literal["auto"], bool, int] = "auto",
        features_selection: Union[Literal["auto"], bool] = "auto",
        start_random_models: Union[Literal["auto"], int] = "auto",
        hill_climbing_steps: Union[Literal["auto"], int] = "auto",
        top_models_to_improve: Union[Literal["auto"], int] = "auto",
        boost_on_errors: Union[Literal["auto"], bool] = "auto",
        kmeans_features: Union[Literal["auto"], bool] = "auto",
        mix_encoding: Union[Literal["auto"], bool] = "auto",
        max_single_prediction_time: Optional[Union[int, float]] = None,
        optuna_time_budget: Optional[int] = None,
        optuna_init_params: dict = {},
        optuna_verbose: bool = True,
        fairness_metric: str = "auto",
        fairness_threshold: Union[Literal["auto"], float] = "auto",
        privileged_groups: Union[Literal["auto"], list] = "auto",
        underprivileged_groups: Union[Literal["auto"], list] = "auto",
        n_jobs: int = -1,
        verbose: int = 1,
        random_state: int = 1234,
        custom_params: Optional[dict] = None,
        feature_discovery: Union[Literal["auto"], bool] = "auto",
    ):
        """
        Initialize `AutoML` object.

        Arguments:
            results_path (str): The path with results. If None, then the name of directory will be generated with the template: AutoML_{number},
                where the number can be from 1 to 1,000 - depends which direcory name will be available.
                If the `results_path` will point to directory with AutoML results (`params.json` must be present),
                then all models will be loaded.

            total_time_limit (int): The scheduling budget in seconds for AutoML training.
                It is not used when `model_time_limit` is not `None`.
                Started folds finish normally, so elapsed time can exceed this target.
                After the first fold, AutoML estimates whether the remaining folds fit.
                Candidates with at least 80% of folds complete may use a finishing reserve
                of up to 10% of this budget, shared across the run. When ensembling is
                enabled, 5% is reserved for ensemble construction. Incomplete candidates
                are excluded from model selection and ensembling.

            mode (str): Can be {`Explain`, `Perform`, `Compete`, `Optuna`}. This parameter defines the goal of AutoML and how intensive the AutoML search will be.

                - `Explain` : To be used when the user wants to explain and understand the data.
                    - Uses a 75%/25% training/validation split.
                    - Uses the following models: `Baseline`, `Linear`, `Decision Tree`, `Random Forest`, `XGBoost`, `Neural Network`, and `Ensemble`.
                    - Has full explanations in reports: learning curves, importance plots, and SHAP plots.
                - `Perform` : To be used when the user wants to train a model that will be used in real-life use cases.
                    - Uses ordinary 5-fold CV, or up to 8 folds for small datasets or rare classes. Fold counts are limited by class counts.
                    - Uses the following models: `Linear`, `Random Forest`, `LightGBM`, `XGBoost`, `CatBoost`, `Neural Network`, and `Ensemble`.
                    - Has learning curves and importance plots in reports.
                - `Compete` : To be used for machine learning competitions (maximum performance).
                    - With automatic validation, uses nested CV below 20,000 training rows: 8 outer folds, evaluating 1 of 8 inner splits per outer fold. At 20,000 rows or more, uses ordinary 8-fold CV. Counts shrink when needed for feasible splits, not for short budgets.
                    - Uses `Decision Tree`, `Linear`, `Random Forest`, `Extra Trees`, `LightGBM`, `XGBoost`, `CatBoost`, `Neural Network`, and `Ensemble`,
                        with optional RealMLP, TabM, Kumo and TabICLv2 when available. Stacking is disabled for nested validation.
                    - It has only learning curves in the reports.
                - `Optuna` : To be used for creating highly-tuned machine learning models.
                    - Uses ordinary 10-fold CV, capped at 8 folds for small datasets or rare classes, and further limited by class counts.
                    - It tunes with Optuna the following algorithms: `Random Forest`, `Extra Trees`, `LightGBM`, `XGBoost`, `CatBoost`, `Neural Network`.
                    - It applies `Ensemble` and `Stacking` for trained models.
                    - It has only learning curves in the reports.

            ml_task (str): Can be {"auto", "binary_classification", "multiclass_classification", "regression"}.

                - If left `auto` AutoML will try to guess the task based on target values.
                - If there will be only 2 values in the target, then task will be set to `"binary_classification"`.
                - If number of values in the target will be between 2 and 20 (included), then task will be set to `"multiclass_classification"`.
                - In all other casses, the task is set to `"regression"`.

            model_time_limit (int): The time limit for training a single model, in seconds.
                If `model_time_limit` is set, the `total_time_limit` is not respected.
                The single model can contain several learners. This is a scheduling
                target checked between completed folds, not a cutoff inside a fit.
                A started fold finishes normally; elapsed time may exceed the target.
                The global finishing reserve does not apply to this explicit per-model limit.

                For example, in the case of 10-fold cross-validation, one model will have 10 learners.
                The `model_time_limit` is the time for all 10 learners.

            algorithms (list of str): The list of algorithms that will be used in the training.
                The algorithms can be:

                - `Baseline`,
                - `Linear`,
                - `Decision Tree`,
                - `Random Forest`,
                - `Extra Trees`,
                - `LightGBM`,
                - `Xgboost`,
                - `CatBoost`,
                - `Neural Network`,
                - `RealMLP` (Compete only; optional: install `mljar-supervised[realmlp]`),
                - `TabM` (mini only, Compete only; install `mljar-supervised[tabm]`),
                - `Kumo` and `TabICLv2` (Compete only; install `[tfm]`, which includes the tested SDM backend from PyPI),
                - `Nearest Neighbors`,


            train_ensemble (boolean): Whether an ensemble gets created at the end of the training.

            stack_models (boolean): Whether a models stack gets created at the end of the training. Stack level is 1.
                Automatic nested validation disables stacking. Eligible stacking
                requires ordinary, non-repeated K-fold validation.
                Classification stacking is disabled if any observed class has less than
                15% of the training rows, even when set to True. Counts exclude missing
                targets and ignore sample weights. Regression and ordinary ensembles
                are unchanged. Other validation and resource constraints still apply.

            eval_metric (str or function): The metric to be used in early stopping and to compare models.

                - for binary classification: `logloss`, `auc`, `f1`, `f1_micro`, `f1_macro`, `f1_weighted`, `f2`, `f2_micro`, `f2_macro`, `f2_weighted`, `f0.5`, `f0.5_micro`, `f0.5_macro`, `f0.5_weighted`, `average_precision`, `accuracy` - default is logloss (if left "auto")
                - for multiclass classification: `logloss`, `f1`, `f1_micro`, `f1_macro`, `f1_weighted`, `f2`, `f2_micro`, `f2_macro`, `f2_weighted`, `f0.5`, `f0.5_micro`, `f0.5_macro`, `f0.5_weighted`, `accuracy` - default is `logloss` (if left "auto")
                - for regression: `rmse`, `mse`, `mae`, `r2`, `mape`, `spearman`, `pearson` - default is `rmse` (if left "auto")

                `f1` keeps its existing behavior: positive-class F1 for binary tasks and micro F1
                for multiclass tasks. `f1_macro` averages classes equally; `f1_weighted` weights
                each class by its support. `f1_micro` aggregates counts across all classes and
                equals accuracy for single-label classification. `score()` returns accuracy for
                classification regardless of `eval_metric`.
                `f2` and `f0.5` use the same binary and multiclass averaging rules for
                F-beta with beta=2 and beta=0.5, respectively.

                You can also pass a custom Python function directly. The expected interface is:

                `def my_metric(y_true, y_predicted, sample_weight=None): return score`

                The returned value is always minimized. If you want to maximize a metric,
                for example precision or F1, return its negative value. For classification
                tasks, `y_predicted` can contain probabilities, so thresholding or `argmax`
                might be needed inside the custom metric.

            validation_strategy (dict or "auto"): Choose a training/validation split,
                K-fold CV, or custom splits. Explicit settings are preserved.
                Automatic Compete validation uses nested CV below 20,000 training
                rows and ordinary 8-fold CV otherwise, with one repeat. Nested CV
                evaluates one sampled inner split per outer fold; inner scores rank
                configurations, while mean outer-fold scores guide ensemble selection
                and appear in HTML reports. Split and sampling seeds are 1906.
                Fold counts are reduced when row or class counts require it.
                With sensitive_features, automatic validation uses ordinary 8-fold
                CV in every mode, limited by available rows and class counts.
                Nested validation is not supported with fairness.
                For Perform and Optuna, fewer than 5,000 training rows or fewer
                than 250 samples in the smallest class selects up to 8 ordinary
                folds with one repeat. Compete and fairness keep their fold counts
                fixed after checking split feasibility.

                Example:

                    Cross-validation example:
                    {
                        "validation_type": "kfold",
                        "k_folds": 5,
                        "shuffle": True,
                        "stratify": True,
                        "random_seed": 123
                    }

                    Training/validation split example:
                    {
                        "validation_type": "split",
                        "train_ratio": 0.75,
                        "shuffle": True,
                        "stratify": True
                    }

            explain_level (int): The level of explanations included to each model:

                - if `explain_level` is `0` no explanations are produced.
                - if `explain_level` is `1` the following explanations are produced: importance plot (with permutation method), for decision trees produce tree plots, for linear models save coefficients.
                - if `explain_level` is `2` the following explanations are produced: the same as `1` plus SHAP explanations and model blueprints embedded in each model's README.

                If left `auto` AutoML will produce explanations based on the selected `mode`.

            golden_features (boolean or int): Whether to use golden features (and how many should be added)
                If left `auto` AutoML will use golden features based on the selected `mode`:

                - If `mode` is "Explain", `golden_features` = False.
                - If `mode` is "Perform", `golden_features` = False.
                - If `mode` is "Compete", `golden_features` = True.

                If `boolean` value is set then the number of Golden Features is set automatically.
                It is set to min(100, max(10, 0.1*number_of_input_features)).

                In Compete, this is the shortlist size per discovery fold. A separate
                five-fold search uses all training rows; only formulas shortlisted
                in all five folds are retained. The final count can be smaller or zero.
                Up to three non-TFM families try these shared formulas; Kumo and
                TabICLv2 do not use Golden Features. Discovery uses labels, so shared
                formulas affect validation independence. Set False for independent
                outer validation and keep test data outside fit(). In other modes,
                an explicit positive int requests that many features per learner.

            feature_discovery (boolean or "auto"): Generate up to three reusable feature
                sets with the included features-goldmine package and try them on the
                best current models. Runs after golden_features and shares its time
                allocation. "auto" leaves this disabled in every mode.
                Set True to enable it with supported shuffled split/K-fold validation.
                Nested validation disables this stage even when True is requested.
                Use an explicit ordinary shuffled split or K-fold strategy to enable
                it in Compete on small datasets. Other unsupported configurations
                raise an error.

            features_selection (boolean): Whether to do features_selection
                If left `auto` AutoML will do feature selection based on the selected `mode`:

                - If `mode` is "Explain", `features_selection` = False.
                - If `mode` is "Perform", `features_selection` = False.
                - If `mode` is "Compete", `features_selection` = False.

                In nested validation, the best inner-scoring candidate supplies the
                input feature set. A LightGBM selector uses the first sampled inner
                split of the first outer fold; Golden Features are included only if
                that candidate uses them. The selected columns are shared across
                folds, introducing cross-outer validation leakage. Leave disabled
                for independent outer validation.

            start_random_models (int): Number of starting random models to try.
                If left `auto` AutoML will select it based on the selected `mode`:

                - If `mode` is "Explain", `start_random_models` = 1.
                - If `mode` is "Perform", `start_random_models` = 5.
                - If `mode` is "Compete", `start_random_models` = 10.

            hill_climbing_steps (int): Number of steps to perform during hill climbing.
                If left `auto` AutoML will select it based on the selected `mode`:

                - If `mode` is "Explain", `hill_climbing_steps` = 0.
                - If `mode` is "Perform", `hill_climbing_steps` = 2.
                - If `mode` is "Compete", `hill_climbing_steps` = 2.

            top_models_to_improve (int): Number of best models to improve in `hill_climbing` steps.
                If left `auto` AutoML will select it based on the selected `mode`:

                - If `mode` is "Explain", `top_models_to_improve` = 0.
                - If `mode` is "Perform", `top_models_to_improve` = 2.
                - If `mode` is "Compete", `top_models_to_improve` = 3.

            boost_on_errors (boolean or "auto"): Whether to train an additional model emphasizing errors from a previous model. Disabled by default; set True to enable it with compatible validation.

            kmeans_features (boolean or "auto"): Whether to train models with k-means generated features. Disabled by default; set True to enable it.

            mix_encoding (boolean): Whether a model with mixed encoding should be trained. Mixed encoding is the encoding that uses label encoding
                for categoricals with more than 25 categories, and one-hot binary encoding for other categoricals. It is only applied if there are
                categorical features with cardinality smaller than 25. By default it is available in the `Compete` mode.

            max_single_prediction_time (int or float): The limit for prediction time for single sample. Use it if you want to have a model with fast predictions.
                Ideal for creating ML pipelines used as REST API. Time is in seconds. By default (`max_single_prediction_time=None`) models are not optimized for fast predictions,
                except the mode `Perform`. For the mode `Perform` the default is `0.5` seconds.

            optuna_time_budget (int): The time in seconds which should be used by Optuna to tune each algorithm. It is time for tuning single algorithm.
                If you select two algorithms: Xgboost and CatBoost, and set optuna_time_budget=1000, then Xgboost will be tuned for 1000 seconds and CatBoost will be tuned for 1000 seconds.
                What is more, the tuning is made for each data type, for example for raw data and for data with inserted Golden Features.
                This parameter is only used when `mode="Optuna"`. If you set `mode="Optuna"` and forget to set this parameter, it will be set to 3600 seconds.

            optuna_init_params (dict): If you have already tuned parameters from Optuna you can reuse them by setting this parameter.
                This parameter is only used when `mode="Optuna"`. The dict should have structure and params as specified in the MLJAR AutoML .

            optuna_verbose (boolean): If true the Optuna tuning details are displayed. Set to `True` by default.

            fairness_metric (string): Name of fairness metric that will be used for assessing fairness criteria.
                Available metrics for binary and multiclass classification:

                - `demographic_parity_difference`,
                - `demographic_parity_ratio` - default metric,
                - `equalized_odds_difference`,
                - `equalized_odds_ratio`.

                Metrics for regression:

                - `group_loss_difference`,
                - `group_loss_ratio` - default metric.


            fairness_threshold (float): The treshold value for fairness metric.
                The direction optimization (below or above threshold) of fairness metric is determined automatically.

                Default values:

                - for `demographic_parity_difference` the metric value should be below 0.1,
                - for `demographic_parity_ratio` the metric value should be above 0.8,
                - for `equalized_odds_difference` the metric value should be below 0.1,
                - for `equalized_odds_ratio` the metric value shoule be above 0.8.
                - for `group_loss_ratio` the metric value shoule be above 0.8.

                For `group_loss_difference` the default threshold value can't be set because it depends on the dataset.
                If `group_loss_difference` metric is used and `fairness_threshold` is not specified manually, then an exception will be raised.

            privileged_groups (list): The list of privileged groups.

                By default, list of privileged groups are automatically detected based on fairness metrics.
                For example, in binary classification task, a privileged group is the one with the highest selection rate.

                Example value: `[{"sex": "Male"}]`

            underprivileged_groups (list): The list of underprivileged groups.

                By default, list of underprivileged groups are automatically detected based on fairness metrics.
                For example, in binary classification task, an underprivileged group is the one with the lowest selection rate.

                Example value: `[{"sex": "Female"}]`

            n_jobs (int): Number of CPU cores to be used. By default is set to `-1` which means using all processors.
                For Neural Network, explicit limits control BLAS threads during fitting and prediction;
                `-1` preserves the numerical libraries' existing thread settings. These native thread
                limits are process-wide while the operation runs, not per Python thread.

            verbose (int): Nonnegative verbosity setting. Use `0` to hide
                AutoML progress messages or `1` (the default) to show them.

            random_state (int): Controls the randomness of the `AutoML`

            custom_params (dict): Fixed algorithm-specific overrides, keyed by algorithm
                name, for example `{"realmlp": {"device": "auto", "hidden_width": 64}}`.
                Names are case-insensitive; spaces, underscores and hyphens are ignored.
                Overrides remain fixed during random search and hill climbing.
                Kumo and TabICLv2 accept `precision="fp16"` or `"fp32"`.
                Without a precision override, CUDA uses FP16 and CPU uses FP32.
                Kumo and TabICLv2 use an ordered search with fixed precision,
                rather than random search or precision tuning. Kumo uses at most
                16 estimators. See the algorithm guide for supported overrides.
                Custom overrides are currently unsupported in Optuna mode.
                Compete automatically includes RealMLP and TabM mini when their optional dependencies are installed.
                Providing overrides alone does not select an algorithm.


        Examples:

            Binary Classification Example:

            >>> import pandas as pd
            >>> from sklearn.model_selection import train_test_split
            >>> from sklearn.metrics import roc_auc_score
            >>> from supervised import AutoML
            >>> df = pd.read_csv(
            ...        "https://raw.githubusercontent.com/pplonski/datasets-for-start/master/adult/data.csv",
            ...       skipinitialspace=True
            ...    )
            >>> X_train, X_test, y_train, y_test = train_test_split(
            ... df[df.columns[:-1]], df["income"], test_size=0.25
            ... )
            >>> automl = AutoML()
            >>> automl.fit(X_train, y_train)
            >>> y_pred_prob = automl.predict_proba(X_test)[:, 1]
            >>> print(f"AUROC: {roc_auc_score(y_test, y_pred_prob):.4f}")


            Multi-Class Classification Example:

            >>> import pandas as pd
            >>> from sklearn.datasets import load_digits
            >>> from sklearn.metrics import accuracy_score
            >>> from sklearn.model_selection import train_test_split
            >>> from supervised import AutoML
            >>> digits = load_digits()
            >>> X_train, X_test, y_train, y_test = train_test_split(
            ...     digits.data, digits.target, stratify=digits.target, test_size=0.25,
            ...     random_state=123
            ... )
            >>> automl = AutoML(mode="Perform")
            >>> automl.fit(X_train, y_train)
            >>> y_pred = automl.predict(X_test)
            >>> print(f"Accuracy: {accuracy_score(y_test, y_pred):.2f}%")

            Regression Example:

            >>> import pandas as pd
            >>> from sklearn.datasets import fetch_california_housing
            >>> from sklearn.model_selection import train_test_split
            >>> from sklearn.metrics import mean_squared_error
            >>> from supervised import AutoML
            >>> housing = fetch_california_housing()
            >>> X_train, X_test, y_train, y_test = train_test_split(
            ...       pd.DataFrame(housing.data, columns=housing.feature_names),
            ...       housing.target,
            ...       test_size=0.25,
            ...       random_state=123,
            ... )
            >>> automl = AutoML(mode="Compete")
            >>> automl.fit(X_train, y_train)
            >>> print("Test R^2:", automl.score(X_test, y_test))

            Scikit-learn Pipeline Integration Example:

            >>> from imblearn.over_sampling import RandomOverSampler
            >>> from sklearn.pipeline import make_pipeline
            >>> from sklearn.datasets import make_classification
            >>> from sklearn.model_selection import train_test_split
            >>> from supervised import AutoML
            >>> X, y = make_classification()
            >>> X_train, X_test, y_train, y_test = train_test_split(X,y)
            >>> pipeline = make_pipeline(RandomOverSampler(), AutoML())
            >>> print(pipeline.fit(X_train, y_train).score(X_test, y_test))

        """
        super(AutoML, self).__init__()
        # Set user arguments
        self.mode = mode
        self.ml_task = ml_task
        self.results_path = results_path
        self.total_time_limit = total_time_limit
        self.model_time_limit = model_time_limit
        self.algorithms = algorithms
        self.train_ensemble = train_ensemble
        self.stack_models = stack_models
        self.eval_metric = eval_metric
        self.validation_strategy = validation_strategy
        self.verbose = verbose
        self.explain_level = explain_level
        self.golden_features = golden_features
        self.feature_discovery = feature_discovery
        self.features_selection = features_selection
        self.start_random_models = start_random_models
        self.hill_climbing_steps = hill_climbing_steps
        self.top_models_to_improve = top_models_to_improve
        self.boost_on_errors = boost_on_errors
        self.kmeans_features = kmeans_features
        self.mix_encoding = mix_encoding
        self.max_single_prediction_time = max_single_prediction_time
        self.optuna_time_budget = optuna_time_budget
        self.optuna_init_params = optuna_init_params
        self.optuna_verbose = optuna_verbose
        self.fairness_metric = fairness_metric
        self.fairness_threshold = fairness_threshold
        self.privileged_groups = privileged_groups
        self.underprivileged_groups = underprivileged_groups
        self.n_jobs = n_jobs
        self.random_state = random_state
        self.custom_params = custom_params

    def fit(
        self,
        X: Union[numpy.ndarray, pandas.DataFrame],
        y: Union[numpy.ndarray, pandas.Series],
        sample_weight: Optional[Union[numpy.ndarray, pandas.Series]] = None,
        cv: Optional[Union[Iterable, List]] = None,
        sensitive_features: Optional[
            Union[numpy.ndarray, pandas.Series, pandas.DataFrame]
        ] = None,
    ) -> "AutoML":
        """Fit the AutoML model.

        Arguments:
            X (numpy.ndarray or pandas.DataFrame): Training data

            y (numpy.ndarray or pandas.Series): Training targets

            sample_weight (numpy.ndarray or pandas.Series): Training sample weights

            cv (iterable or list): List or iterable with (train, validation) splits representing array of indices.
                It is used only with custom validation (`validation_strategy={'validation_type': 'custom'}`).

            sensitive_features (pandas.Series or pandas.DataFrame): Sensitive features to learn fair models

        Returns:
            AutoML: Returns `self`.
        """
        try:
            original_backend = matplotlib.get_backend()
            matplotlib.use("Agg")
            return self._fit(X, y, sample_weight, cv, sensitive_features)
        except Exception as e:
            raise e
        finally:
            matplotlib.use(original_backend)
            try:
                if 'inline' in original_backend:
                    import matplotlib_inline
                    matplotlib_inline.backend_inline._enable_matplotlib_integration()
            except:
                pass


    def predict(self, X: Union[List, numpy.ndarray, pandas.DataFrame]) -> numpy.ndarray:
        """
        Computes predictions from AutoML best model.

        Arguments:
            X (list or numpy.ndarray or pandas.DataFrame):
                Input values to make predictions on.

        Returns:
            numpy.ndarray:

            - One-dimensional array of class labels for classification.
            - One-dimensional array of predictions for regression.

        Raises:
            AutoMLException: Model has not yet been fitted.
        """
        return self._predict(X)

    def predict_proba(
        self, X: Union[List, numpy.ndarray, pandas.DataFrame]
    ) -> numpy.ndarray:
        """
        Computes class probabilities from AutoML best model.
        This method can only be used for classification tasks.

        Arguments:
            X (list or numpy.ndarray or pandas.DataFrame):
                Input values to make predictions on.

        Returns:
            numpy.ndarray of shape (n_samples, n_classes):
                Matrix of containing class probabilities of the input samples

        Raises:
            AutoMLException: Model has not yet been fitted.

        """
        return self._predict_proba(X)

    def predict_all(
        self, X: Union[List, numpy.ndarray, pandas.DataFrame]
    ) -> pandas.DataFrame:
        """
        Computes both class probabilities and class labels for classification tasks.
        Computes predictions for regression tasks.

        Arguments:
            X (list or numpy.ndarray or pandas.DataFrame):
                Input values to make predictions on.

        Returns:
            pandas.Dataframe:
                Dataframe (n_samples, n_classes + 1) containing both class probabilities and class
                labels of the input samples for classification tasks.
                Dataframe with predictions for regression tasks.

        Raises:
            AutoMLException: Model has not yet been fitted.

        """
        return self._predict_all(X)

    def score(
        self,
        X: Union[numpy.ndarray, pandas.DataFrame],
        y: Optional[Union[numpy.ndarray, pandas.Series]] = None,
        sample_weight: Optional[Union[numpy.ndarray, pandas.Series]] = None,
    ) -> float:
        """Calculates a goodness of `fit` for an AutoML instance.

        Arguments:
            X (numpy.ndarray or pandas.DataFrame):
                Test values to make predictions on.

            y (numpy.ndarray or pandas.Series):
                True labels for X.

            sample_weight (numpy.ndarray or pandas.Series):
                Sample weights.
        Returns:
            float: Returns a goodness of fit measure (higher is better):

            - For classification tasks: returns the mean accuracy on the given test data and labels, regardless of `eval_metric`.
            - For regression tasks: returns the R^2 (coefficient of determination) on the given test data and labels.
        """
        return self._score(X, y, sample_weight)

    def get_feature_importance(
        self, model="best", kind="raw", X=None, y=None
    ) -> pandas.DataFrame:
        """Retrieve permutation feature importance, computing missing values when possible.

        Parameters:
            model (str): ``"best"`` (default), ``"all"``, or an exact saved model
                name. ``"all"`` includes models not loaded for prediction.
            kind (str): ``"raw"`` (default) or ``"normalized"``. Normalization
                applies min-max scaling to each model's complete importance
                vector; constant vectors become zero.
            X (pandas.DataFrame or numpy.ndarray): Optional evaluation features
                in the original input format. Used only for missing importance.
            y (array-like): Evaluation targets, required together with ``X``.
                Prefer held-out data that was not used for training.

        Returns:
            pandas.DataFrame: Columns ``model``, ``feature``, ``importance``,
                sorted by decreasing importance within each model. Raw values
                average available folds/repeats and can be negative. Feature
                names describe preprocessed inputs, including generated and
                stacking features. Ensembles return selection-weighted member
                summaries, not direct ensemble permutation measurements.

        Notes:
            Existing learner CSVs are reused. Missing or invalid CSVs are
            computed using fitted preprocessing and saved for subsequent calls
            when ``X`` and ``y`` are supplied. Training inputs are not retained
            after ``fit()``. Without evaluation data, unavailable learners are
            skipped with a warning; a model with no importance returns no rows.
            An ensemble returns no rows if a member has no importance.
            Supplying new data does not replace existing importance. Partially
            cached models can therefore combine different evaluation datasets.

        Raises:
            ValueError: Invalid ``kind``, ``model`` type, or evaluation inputs.
            AutoMLException: AutoML is unfitted or the model name is unknown.
        """
        from supervised.utils.feature_importance import get_feature_importance

        return get_feature_importance(self, model=model, kind=kind, X=X, y=y)

    def report(self, width=900, height=1200):
        return self._report(width, height)

    def report_structured(self, format="markdown", model_name=None):
        return self._report_structured(format, model_name)

    def app(self, path=None, overwrite=False, title=None, verbose=True):
        from supervised.apps import generate_app

        return generate_app(
            self, path=path, overwrite=overwrite, title=title, verbose=verbose
        )

    def publish_app(
        self,
        url=None,
        path=None,
        overwrite=False,
        title=None,
        open_browser=True,
        timeout=300,
        verbose=True,
    ):
        from supervised.apps import publish_app_from_automl

        return publish_app_from_automl(
            self,
            url=url,
            path=path,
            overwrite=overwrite,
            title=title,
            open_browser=open_browser,
            timeout=timeout,
            verbose=verbose,
        )

    def local_app(self):
        from supervised.apps import run_local_app_from_automl

        return run_local_app_from_automl(self)

    def need_retrain(
        self,
        X: Union[numpy.ndarray, pandas.DataFrame],
        y: Union[numpy.ndarray, pandas.Series],
        sample_weight: Optional[Union[numpy.ndarray, pandas.Series]] = None,
        decrease: float = 0.1,
    ) -> bool:
        """Decides about model retraining based on new data.

        Arguments:
            X (numpy.ndarray or pandas.DataFrame):
                New data.

            y (numpy.ndarray or pandas.Series):
                True labels for X.

            sample_weight (numpy.ndarray or pandas.Series):
                Sample weights.

            decrease (float): The ratio of change in the performance used as a threshold for retraining decision.
                By default, it is set to `0.1` which means that if the performance of AutoML will decrease by 10%
                on new data then there is a need to retrain. This value should be set depending on your project needs.
                Sometimes, 10% is enough, but for some projects, it can be even lower than 1%.

        Returns:
            bool: Decides if there is a need to retrain the AutoML.
        """
        return self._need_retrain(X, y, sample_weight, decrease)
