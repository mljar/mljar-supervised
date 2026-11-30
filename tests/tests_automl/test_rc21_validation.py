import numpy as np
import pandas as pd
import pytest

from supervised import AutoML
from supervised.nested_validation import automatic_policy


@pytest.mark.parametrize('rows,nested', [(9999, True), (10000, True), (19999, True), (20000, False), (25000, False)])
@pytest.mark.parametrize('task', ['regression', 'binary_classification'])
def test_compete_row_boundary(rows, nested, task):
    y = pd.Series(np.arange(rows, dtype=float) if task == 'regression' else np.arange(rows) % 2)
    a = AutoML(mode='Compete', ml_task=task, total_time_limit=30, verbose=0)
    a._mode, a._ml_task = 'Compete', task
    a._configure_auto_cv(y)
    strategy = a._get_validation_strategy()
    assert strategy['validation_type'] == 'kfold'
    assert strategy['k_folds'] == 8 and strategy.get('repeats', 1) == 1
    assert strategy['shuffle'] and strategy['random_seed'] == 1906
    assert ('nested_cv' in strategy) == nested
    if nested:
        policy = strategy['nested_cv']
        assert policy['version'] == 'rc21_sampled_inner_v1'
        assert policy['inner_folds'] == 8
        assert policy['evaluated_inner_folds'] == 1
        assert policy['inner_sampling_seed'] == 1906
    # Even a short budget must not silently substitute holdout or fewer folds.
    a._validation_strategy = strategy
    a._algorithms = ['Decision Tree']
    a._total_time_limit = 30
    a.n_rows_in_, a.n_features_in_, a.n_classes = rows, 200, 20
    a._adjust_validation = False
    a._apply_constraints()
    assert a._validation_strategy == strategy and not a._adjust_validation


def test_large_multiclass_keeps_cv_despite_feature_count():
    a = AutoML(mode='Compete', ml_task='multiclass_classification', verbose=0)
    a._mode, a._ml_task = 'Compete', 'multiclass_classification'
    a._configure_auto_cv(pd.Series(np.arange(20000) % 20))
    a._validation_strategy = a._get_validation_strategy()
    a._algorithms = ['Decision Tree']
    a.n_rows_in_, a.n_features_in_, a.n_classes = 20000, 200, 20
    a._adjust_validation = False
    a._apply_constraints()
    assert a._validation_strategy['k_folds'] == 8
    assert a._validation_strategy['validation_type'] == 'kfold'
    assert not a._adjust_validation


def test_rare_class_caps_nested_inner_and_ordinary_folds():
    p = automatic_policy('Compete', 1000, 'multiclass_classification', 5)
    assert (p['outer_folds'], p['inner_folds'], p['evaluated_inner_folds']) == (5, 4, 1)
    a = AutoML(mode='Compete', ml_task='binary_classification')
    a._mode, a._ml_task = 'Compete', 'binary_classification'
    a._configure_auto_cv(pd.Series([0]*19995+[1]*5))
    strategy = a._get_validation_strategy()
    assert strategy['k_folds'] == 5 and 'nested_cv' not in strategy
