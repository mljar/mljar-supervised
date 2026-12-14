import os
import tempfile
import unittest

from numpy.testing import assert_almost_equal
from sklearn import datasets

from supervised.algorithms.linear import LinearAlgorithm, LinearRegressorAlgorithm
from supervised.utils.metric import Metric


class LinearRegressorAlgorithmTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.X, cls.y = datasets.make_regression(
            n_samples=100, n_features=5, n_informative=4, shuffle=False, random_state=0
        )

    def test_reproduce_fit(self):
        metric = Metric({"name": "mse"})
        params = {"seed": 1, "ml_task": "regression"}
        prev_loss = None
        for _ in range(3):
            model = LinearRegressorAlgorithm(params)
            model.fit(self.X, self.y)
            y_predicted = model.predict(self.X)
            loss = metric(self.y, y_predicted)
            if prev_loss is not None:
                assert_almost_equal(prev_loss, loss)
            prev_loss = loss


class LinearAlgorithmTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.X, cls.y = datasets.make_classification(
            n_samples=100,
            n_features=5,
            n_informative=4,
            n_redundant=1,
            n_classes=2,
            n_clusters_per_class=3,
            n_repeated=0,
            shuffle=False,
            random_state=0,
        )

    def test_reproduce_fit(self):
        metric = Metric({"name": "logloss"})
        params = {"seed": 1, "ml_task": "binary_classification"}
        prev_loss = None
        for _ in range(3):
            model = LinearAlgorithm(params)
            model.fit(self.X, self.y)
            y_predicted = model.predict(self.X)
            loss = metric(self.y, y_predicted)
            if prev_loss is not None:
                assert_almost_equal(prev_loss, loss)
            prev_loss = loss

    def test_fit_predict(self):
        metric = Metric({"name": "logloss"})
        params = {"ml_task": "binary_classification"}
        la = LinearAlgorithm(params)

        la.fit(self.X, self.y)
        y_predicted = la.predict(self.X)
        self.assertTrue(metric(self.y, y_predicted) < 0.6)

    def test_copy(self):
        metric = Metric({"name": "logloss"})
        model = LinearAlgorithm({"ml_task": "binary_classification"})
        model.fit(self.X, self.y)
        y_predicted = model.predict(self.X)
        loss = metric(self.y, y_predicted)

        model2 = LinearAlgorithm({})
        model2 = model.copy()
        self.assertEqual(type(model), type(model2))
        y_predicted = model2.predict(self.X)
        loss2 = metric(self.y, y_predicted)
        assert_almost_equal(loss, loss2)

    def test_save_and_load(self):
        metric = Metric({"name": "logloss"})
        model = LinearAlgorithm({"ml_task": "binary_classification"})
        model.fit(self.X, self.y)
        y_predicted = model.predict(self.X)
        loss = metric(self.y, y_predicted)

        filename = os.path.join(tempfile.gettempdir(), os.urandom(12).hex())

        model.save(filename)
        model2 = LinearAlgorithm({"ml_task": "binary_classification"})
        model2.load(filename)
        # Finished with the file, delete it
        os.remove(filename)

        y_predicted = model2.predict(self.X)
        loss2 = metric(self.y, y_predicted)
        assert_almost_equal(loss, loss2)

    def test_is_fitted(self):
        model = LinearAlgorithm({"ml_task": "binary_classification"})
        self.assertFalse(model.is_fitted())
        model.fit(self.X, self.y)
        self.assertTrue(model.is_fitted())


def test_logistic_constructor_without_n_jobs(monkeypatch):
    import supervised.algorithms.linear as linear

    original = linear.LogisticRegression

    def without_n_jobs(*, max_iter, tol, random_state):
        return original(max_iter=max_iter, tol=tol, random_state=random_state)

    monkeypatch.setattr(linear, 'LogisticRegression', without_n_jobs)
    for task, classes in [('binary_classification', 2), ('multiclass_classification', 3)]:
        X, y = datasets.make_classification(n_samples=90, n_features=5,
            n_informative=3, n_redundant=0, n_classes=classes, random_state=17)
        learner = LinearAlgorithm({'ml_task': task, 'n_jobs': 2, 'seed': 17})
        learner.fit(X, y)
        predictions = learner.predict(X)
        assert predictions.shape == ((90,) if classes == 2 else (90, 3))
        assert learner.model.max_iter == 500
        assert learner.model.random_state == 17


def test_logistic_constructor_preserves_supported_n_jobs(monkeypatch):
    import supervised.algorithms.linear as linear

    original = linear.LogisticRegression
    received = []

    def with_n_jobs(*, max_iter, tol, random_state, n_jobs):
        received.append(n_jobs)
        return original(max_iter=max_iter, tol=tol, random_state=random_state)

    monkeypatch.setattr(linear, 'LogisticRegression', with_n_jobs)
    LinearAlgorithm({'ml_task': 'binary_classification', 'n_jobs': 2})
    LinearAlgorithm({'ml_task': 'binary_classification'})
    assert received == [2, -1]
