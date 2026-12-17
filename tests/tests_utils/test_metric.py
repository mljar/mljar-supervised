import unittest

import numpy as np
from numpy.testing import assert_almost_equal
from sklearn.metrics import fbeta_score

from supervised.utils.metric import (
    CatBoostEvalMetricFbeta,
    FBETA_METRICS,
    Metric,
    UserDefinedEvalMetric,
    lightgbm_eval_metric_fbeta,
    xgboost_eval_metric_fbeta,
)


class MetricTest(unittest.TestCase):
    def test_create(self):
        params = {"name": "logloss"}
        m = Metric(params)
        y_true = np.array([0, 0, 1, 1])
        y_predicted = np.array([0, 0, 1, 1])
        score = m(y_true, y_predicted)
        self.assertTrue(score < 0.1)
        y_true = np.array([0, 0, 1, 1])
        y_predicted = np.array([1, 1, 0, 0])
        score = m(y_true, y_predicted)
        self.assertTrue(score > 1.0)

    def test_metric_improvement(self):
        params = {"name": "logloss"}
        m = Metric(params)
        y_true = np.array([0, 0, 1, 1])
        y_predicted = np.array([0, 0, 0, 1])
        score_1 = m(y_true, y_predicted)
        y_true = np.array([0, 0, 1, 1])
        y_predicted = np.array([0, 0, 1, 1])
        score_2 = m(y_true, y_predicted)
        self.assertTrue(m.improvement(score_1, score_2))

    def test_sample_weight(self):
        metrics = ["logloss", "auc", "acc", "rmse", "mse", "mae", "r2", "mape"]
        for m in metrics:
            metric = Metric({"name": m})
            y_true = np.array([0, 0, 1, 1])
            y_predicted = np.array([0, 0, 0, 1])
            sample_weight = np.array([1, 1, 1, 1])

            score_1 = metric(y_true, y_predicted)
            score_2 = metric(y_true, y_predicted, sample_weight)
            assert_almost_equal(score_1, score_2)

    def test_r2_metric(self):
        params = {"name": "r2"}
        m = Metric(params)
        y_true = np.array([0, 0, 1, 1])
        y_predicted = np.array([0, 0, 1, 1])
        score = m(y_true, y_predicted)
        self.assertEqual(score, -1.0)  # negative r2

    def test_mape_metric(self):
        params = {"name": "mape"}
        m = Metric(params)
        y_true = np.array([0, 0, 1, 1])
        y_predicted = np.array([0, 0, 1, 1])
        score = m(y_true, y_predicted)
        self.assertEqual(score, 0.0)

    def test_user_defined_metric(self):
        def custom(x, y, sample_weight=None):
            return np.sum(x + y)

        UserDefinedEvalMetric().set_metric(custom)

        params = {"name": "user_defined_metric"}
        m = Metric(params)

        a = np.array([1, 1, 1])

        score = m(a, a)
        self.assertEqual(score, 6)


class _DummyDMatrix:
    def __init__(self, labels, weights=None):
        self.labels = labels
        self.weights = np.array([]) if weights is None else weights

    def get_label(self):
        return self.labels

    def get_weight(self):
        return self.weights


class FbetaMetricTest(unittest.TestCase):
    def test_binary_fbeta_metrics(self):
        y_true = np.array([0, 0, 1, 1, 1, 0, 1])
        y_predicted = np.array([0.1, 0.8, 0.7, 0.4, 0.9, 0.2, 0.6])
        y_labels = (y_predicted > 0.5).astype(int)

        for name, (beta, average) in FBETA_METRICS.items():
            metric = Metric({"name": name})
            expected = -fbeta_score(
                y_true,
                y_labels,
                beta=beta,
                average=average or "binary",
                labels=[0, 1] if average is not None else None,
                zero_division=0 if average is not None else "warn",
            )
            self.assertTrue(metric.is_negative())
            self.assertTrue(Metric.optimize_negative(name))
            assert_almost_equal(metric(y_true, y_predicted), expected)

    def test_multiclass_fbeta_metrics(self):
        y_true = np.array([0, 1, 2, 0, 1, 2, 2])
        y_predicted = np.array(
            [
                [0.8, 0.1, 0.1],
                [0.1, 0.8, 0.1],
                [0.1, 0.1, 0.8],
                [0.6, 0.2, 0.2],
                [0.2, 0.5, 0.3],
                [0.2, 0.2, 0.6],
                [0.7, 0.1, 0.2],
            ]
        )
        y_labels = y_predicted.argmax(axis=1)

        for name, (beta, average) in FBETA_METRICS.items():
            metric = Metric({"name": name})
            expected = -fbeta_score(
                y_true,
                y_labels,
                beta=beta,
                average=average or "micro",
                labels=np.arange(3) if average is not None else None,
                zero_division=0 if average is not None else "warn",
            )
            assert_almost_equal(metric(y_true, y_predicted), expected)

    def test_fbeta_sample_weight(self):
        y_true = np.array([0, 1, 1, 0, 1])
        y_predicted = np.array([0.2, 0.7, 0.4, 0.8, 0.9])
        sample_weight = np.array([1, 2, 3, 4, 5])
        metric = Metric({"name": "f2"})
        expected = -fbeta_score(
            y_true,
            (y_predicted > 0.5).astype(int),
            beta=2.0,
            average="binary",
            sample_weight=sample_weight,
        )
        assert_almost_equal(metric(y_true, y_predicted, sample_weight), expected)

    def test_fbeta_eval_functions(self):
        target = np.array([0, 1, 1, 0, 1])
        probabilities = np.array([0.1, 0.8, 0.6, 0.4, 0.9])
        catboost_scores = np.log(probabilities / (1.0 - probabilities))
        labels = (probabilities > 0.5).astype(int)
        dtrain = _DummyDMatrix(target)

        for name in ("f2", "f2_macro", "f0.5_weighted"):
            beta, average = FBETA_METRICS[name]
            expected = fbeta_score(
                target,
                labels,
                beta=beta,
                average=average or "binary",
                labels=[0, 1] if average is not None else None,
                zero_division=0 if average is not None else "warn",
            )

            metric_name, score = xgboost_eval_metric_fbeta(
                probabilities, dtrain, metric_name=name
            )
            self.assertEqual(metric_name, name)
            assert_almost_equal(score, -expected)

            metric_name, score = xgboost_eval_metric_fbeta(
                probabilities, dtrain, metric_name=name, maximize=True
            )
            self.assertEqual(metric_name, name)
            assert_almost_equal(score, expected)

            metric_name, score, higher_is_better = lightgbm_eval_metric_fbeta(
                probabilities, dtrain, metric_name=name
            )
            self.assertEqual(metric_name, name)
            self.assertTrue(higher_is_better)
            assert_almost_equal(score, expected)

            catboost_metric = CatBoostEvalMetricFbeta(name)
            self.assertTrue(catboost_metric.is_max_optimal())
            error, _ = catboost_metric.evaluate([catboost_scores], target, None)
            assert_almost_equal(error, expected)

    def test_catboost_fbeta_multiclass(self):
        target = np.array([0, 1, 2, 0, 1, 2])
        probabilities = np.array(
            [
                [0.8, 0.1, 0.1],
                [0.1, 0.8, 0.1],
                [0.1, 0.1, 0.8],
                [0.6, 0.2, 0.2],
                [0.2, 0.5, 0.3],
                [0.2, 0.2, 0.6],
            ]
        )
        expected = fbeta_score(
            target,
            probabilities.argmax(axis=1),
            beta=2.0,
            average="macro",
            labels=np.arange(3),
            zero_division=0,
        )
        catboost_metric = CatBoostEvalMetricFbeta("f2_macro")
        error, _ = catboost_metric.evaluate(
            [probabilities[:, i] for i in range(3)], target, None
        )
        assert_almost_equal(error, expected)
