import shutil
import unittest

import numpy as np

from supervised import AutoML


class AutoMLStackModelsConstraintsTest(unittest.TestCase):
    automl_dir = "AutoMLStackModelsConstraintsTest"

    def tearDown(self):
        shutil.rmtree(self.automl_dir, ignore_errors=True)

    def test_allow_stack_models(self):
        X = np.random.uniform(size=(100, 2))
        y = np.random.randint(0, 2, size=(100,))
        X[:, 0] = y
        X[:, 1] = -y

        automl = AutoML(
            results_path=self.automl_dir,
            total_time_limit=5,
            mode="Compete",
            validation_strategy={"validation_type": "kfold", "k_folds": 5},
        )
        automl.fit(X, y)
        self.assertTrue(automl._stack_models)
        self.assertTrue(automl.tuner._stack_models)
        self.assertTrue(automl._time_ctrl._is_stacking)

    def test_disable_stack_models(self):
        X = np.random.uniform(size=(100, 2))
        y = np.random.randint(0, 2, size=(100,))
        X[:, 0] = y
        X[:, 1] = -y

        automl = AutoML(
            results_path=self.automl_dir,
            total_time_limit=5,
            mode="Compete",
            validation_strategy={"validation_type": "split"},
        )
        automl.fit(X, y)
        self.assertFalse(automl._stack_models)
        self.assertFalse(automl.tuner._stack_models)
        self.assertFalse(automl._time_ctrl._is_stacking)

    def test_disable_stack_models_nested_validation(self):
        X = np.random.uniform(size=(100, 2))
        y = np.random.randint(0, 2, size=(100,))
        X[:, 0] = y
        X[:, 1] = -y

        automl = AutoML(
            results_path=self.automl_dir, total_time_limit=120, mode="Compete",
            algorithms=["Decision Tree"], start_random_models=1, hill_climbing_steps=0,
            n_jobs=2
        )
        automl.fit(X, y)
        self.assertIn("nested_cv", automl._validation_strategy)
        self.assertFalse(automl._adjust_validation)
        # the stacking should be disabled
        # because automatic validation is nested
        self.assertFalse(automl._stack_models)
        self.assertFalse(automl.tuner._stack_models)
        self.assertFalse(automl._time_ctrl._is_stacking)
