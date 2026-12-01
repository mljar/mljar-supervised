import importlib.util
import json

import numpy as np
import pandas as pd
import pytest
from sklearn.datasets import make_classification, make_regression

from supervised import AutoML
from supervised.nested_validation import automatic_policy


def test_nested_threshold_and_rare_class_policy():
    assert automatic_policy('Compete', 19999, 'regression')['outer_folds'] == 8
    assert automatic_policy('Compete', 20000, 'regression') is None
    assert automatic_policy('Perform', 512, 'regression') is None
    p = automatic_policy('Compete', 598, 'multiclass_classification', 5)
    assert (p['outer_folds'], p['inner_folds']) == (5, 4)


@pytest.mark.parametrize('task', ['binary_classification', 'multiclass_classification', 'regression'])
def test_actual_automl_nested_scoring_refit_and_reload(tmp_path, task):
    if task == 'regression':
        X, y = make_regression(n_samples=120, n_features=4, random_state=1906)
    else:
        X, y = make_classification(n_samples=120, n_features=4, n_informative=3,
            n_redundant=0, n_classes=3 if task.startswith('multi') else 2, random_state=1906)
    X = pd.DataFrame(X)
    root = tmp_path / task
    automl = AutoML(results_path=str(root), mode='Compete', ml_task=task,
        algorithms=['Linear'], total_time_limit=90, train_ensemble=True,
        start_random_models=1, hill_climbing_steps=0, verbose=0, explain_level=0, n_jobs=2)
    automl.fit(X, y)
    assert automl._ensemble_family_policy is None
    assert automl._validation_strategy['nested_cv']['inner_folds'] == 8
    model = next(m for m in automl._models if m.get_type() == 'Linear')
    audit = json.loads((root/model.get_name()/'nested-validation.json').read_text())
    assert len(audit['inner_scores']) == 8
    assert model.get_final_loss() == pytest.approx(np.mean(audit['inner_scores']))
    assert model.get_selection_loss() == audit['outer_mean_loss']
    assert len(model.learners) == 8
    assert len(model.get_out_of_folds()) == len(X)
    rows = []
    for fold in audit['folds']:
        assert set(fold['train_rows']).isdisjoint(fold['outer_rows'])
        assert fold['refit_training_rows'] == len(fold['train_rows'])
        assert fold['outer_labels_used_for_refit'] is False
        assert fold['candidate_sha256'] == audit['candidate_sha256']
        rows += fold['outer_rows']
    assert sorted(rows) == list(range(len(X)))
    before = automl.predict_all(X.iloc[:12])
    reloaded = AutoML(results_path=str(root))
    after = reloaded.predict_all(X.iloc[:12])
    pd.testing.assert_frame_equal(before, after, check_exact=False, rtol=1e-6, atol=1e-7)
    assert not (root/'errors.md').exists()


def test_explicit_cv_remains_explicit():
    automl = AutoML(mode='Compete', ml_task='regression', validation_strategy={'validation_type':'kfold', 'k_folds':3})
    automl._mode, automl._ml_task = 'Compete', 'regression'
    automl._configure_auto_cv(pd.Series(range(100)))
    assert 'nested_cv' not in automl._get_validation_strategy()


def test_five_rare_rows_sample_one_of_four_inner_folds_without_duplication(tmp_path):
    X = pd.DataFrame(np.random.default_rng(1906).normal(size=(105, 4)))
    y = np.array([0] * 65 + [1] * 35 + [2] * 5)
    root = tmp_path / 'rare'
    automl = AutoML(results_path=str(root), mode='Compete', ml_task='multiclass_classification',
        eval_metric='logloss', algorithms=['Linear'], total_time_limit=120,
        start_random_models=1, hill_climbing_steps=0, verbose=0, explain_level=0, n_jobs=2)
    automl.fit(X, y)
    model = next(m for m in automl._models if m.get_type() == 'Linear')
    audit = json.loads((root / model.get_name() / 'nested-validation.json').read_text())
    assert len(audit['inner_scores']) == 5
    assert np.isfinite(audit['inner_scores']).all()
    assert (audit['policy']['outer_folds'], audit['policy']['inner_folds']) == (5, 4)
    assert len(model.get_out_of_folds()) == 105
    for fold in audit['folds']:
        assert len(fold['train_rows']) == 84
        assert (y[fold['train_rows']] == 2).sum() == 4
        assert (y[fold['outer_rows']] == 2).sum() == 1
        assert len(fold['selected_inner_folds']) == 1
        assert len(fold['inner_splits']) == 1
        split = fold['inner_splits'][0]
        train, valid = split['train_rows'], split['validation_rows']
        assert set(train).isdisjoint(valid)
        assert set(train) | set(valid) == set(fold['train_rows'])
        assert (y[train] == 2).sum() == 3
        assert (y[valid] == 2).sum() == 1
    assert not (root / 'errors.md').exists()


@pytest.mark.parametrize('minority,expected', [(5, (5, 4)), (4, (4, 3)), (3, (3, 2))])
def test_small_class_feasibility(minority, expected):
    policy = automatic_policy('Compete', 100, 'binary_classification', minority)
    assert (policy['outer_folds'], policy['inner_folds']) == expected
    assert policy['version'] == 'rc21_sampled_inner_v1'
    assert (policy['requested_outer_folds'], policy['requested_inner_folds']) == (8, 8)


def test_too_few_minority_rows_rejected():
    from supervised.exceptions import AutoMLException
    with pytest.raises(AutoMLException, match='two feasible'):
        automatic_policy('Compete', 100, 'binary_classification', 2)


@pytest.mark.parametrize('version,outer,inner', [('rc15_nested_v1',8,5), ('rc16_nested_v1',5,3), ('rc18_sampled_inner_v1',8,8), ('rc21_nested_v1',8,5)])
def test_saved_validation_policy_is_not_reconfigured(tmp_path,version,outer,inner):
    policy = dict(version=version, outer_folds=outer, inner_folds=inner,
                  requested_outer_folds=outer, requested_inner_folds=inner, training_rows=120)
    if version == 'rc18_sampled_inner_v1':
        policy.update(evaluated_inner_folds=1, inner_sampling_seed=1906)
    strategy = dict(validation_type='kfold', k_folds=outer, repeats=1, shuffle=True,
                    stratify=False, random_seed=1906, nested_cv=policy)
    X, y = make_regression(n_samples=120, n_features=4, random_state=1906)
    root = tmp_path/'saved_rc15_policy'
    a = AutoML(results_path=str(root), mode='Compete', algorithms=['Linear'],
        validation_strategy=strategy, total_time_limit=90, n_jobs=2,
        start_random_models=1, hill_climbing_steps=0, verbose=0, explain_level=0)
    a.fit(pd.DataFrame(X), y)
    audit = next(json.loads(p.read_text()) for p in root.glob('*/nested-validation.json'))
    assert len(audit['inner_scores']) == outer * policy.get('evaluated_inner_folds', inner)
    b = AutoML(results_path=str(root))
    b.load(str(root))
    assert b._validation_strategy['nested_cv'] == policy
    np.testing.assert_allclose(a.predict(pd.DataFrame(X[:10])), b.predict(pd.DataFrame(X[:10])))


def test_sampled_splits_reproducible_and_preserve_eight_fold_train_size():
    from supervised.nested_validation import sampled_inner_splits
    y = pd.Series(np.tile([0, 1], 80))
    choices = []
    for outer in range(8):
        chosen, splits = sampled_inner_splits(y, 8, True, 1906, outer, 1906, 1)
        again, repeated = sampled_inner_splits(y, 8, True, 1906, outer, 1906, 1)
        assert chosen == again and len(chosen) == 1
        tr, va = splits[0]
        np.testing.assert_array_equal(tr, repeated[0][0])
        assert len(tr) == 140 and len(va) == 20
        assert not set(tr) & set(va)
        assert y.iloc[va].value_counts().tolist() == [10, 10]
        choices.extend(chosen)
    assert len(set(choices)) > 1


@pytest.mark.parametrize('algorithm', ['LightGBM', 'Xgboost', 'CatBoost', 'RealMLP', 'TabM'])
def test_sampled_inner_early_stopping_and_outer_refit(tmp_path, algorithm):
    if algorithm in ('RealMLP', 'TabM') and any(
        importlib.util.find_spec(module) is None for module in ('torch', 'pytabkit')
    ):
        pytest.skip('Install mljar-supervised[realmlp] to test optional neural refits')
    X, y = make_regression(n_samples=80, n_features=3, random_state=1906)
    policy = dict(version='rc17_sampled_inner_v1', outer_folds=2, inner_folds=8,
                  evaluated_inner_folds=1, inner_sampling_seed=1906)
    strategy = dict(validation_type='kfold', k_folds=2, repeats=1, shuffle=True,
                    stratify=False, random_seed=1906, nested_cv=policy)
    root = tmp_path/algorithm
    custom = {}
    if algorithm in ('RealMLP', 'TabM'):
        custom[algorithm.lower()] = dict(device='cpu', n_epochs=2, checkpoint_interval=1)
    model = AutoML(results_path=str(root), mode='Compete', algorithms=[algorithm],
        validation_strategy=strategy, total_time_limit=180, n_jobs=2, custom_params=custom,
        start_random_models=1, hill_climbing_steps=0, verbose=0, explain_level=0,
        train_ensemble=False, stack_models=False, golden_features=False, features_selection=False,
        feature_discovery=False, kmeans_features=False, boost_on_errors=False, mix_encoding=False)
    model.fit(pd.DataFrame(X), y)
    candidate = next(m for m in model._models if m.get_type() == algorithm)
    audit = json.loads((root/candidate.get_name()/'nested-validation.json').read_text())
    assert len(audit['inner_scores']) == 2
    assert audit['score_source'] == 'sampled_inner_mean'
    for fold in audit['folds']:
        assert len(fold['selected_inner_folds']) == 1 and len(fold['inner_scores']) == 1
        split = fold['inner_splits'][0]
        assert len(split['train_rows']) == 35 and len(split['validation_rows']) == 5
        assert not set(split['validation_rows']) & set(fold['outer_rows'])
        params = fold['refit_params']
        if algorithm in ('RealMLP', 'TabM'):
            assert 1 <= params['n_epochs'] <= 2
            assert params['shared_checkpoint_selection'] is False
        else:
            assert params['num_boost_round'] > 0
    before = model.predict(pd.DataFrame(X[:6]))
    after = AutoML(results_path=str(root)).predict(pd.DataFrame(X[:6]))
    np.testing.assert_allclose(before, after, rtol=1e-5, atol=1e-7)


def test_inner_score_preserves_float64_targets_with_float32_predictions(tmp_path, monkeypatch):
    from supervised.algorithms.linear import LinearRegressorAlgorithm
    original = LinearRegressorAlgorithm.predict
    def predict_float32(self, X):
        return (original(self, X) + 0.01).astype(np.float32)
    monkeypatch.setattr(LinearRegressorAlgorithm, 'predict', predict_float32)
    X = pd.DataFrame({'x': np.arange(80, dtype=float)})
    y = X.x.to_numpy() * np.pi + 1000.123456789
    root = tmp_path/'mixed_precision'
    strategy = dict(validation_type='kfold', k_folds=2, repeats=1, shuffle=True,
                    stratify=False, random_seed=1906,
                    nested_cv=dict(version='rc17_sampled_inner_v1', outer_folds=2,
                                   inner_folds=8, evaluated_inner_folds=1, inner_sampling_seed=1906))
    a = AutoML(results_path=str(root), mode='Compete', algorithms=['Linear'],
               validation_strategy=strategy, total_time_limit=90, n_jobs=1,
               start_random_models=1, hill_climbing_steps=0, train_ensemble=False,
               stack_models=False, golden_features=False, features_selection=False,
               feature_discovery=False, kmeans_features=False, boost_on_errors=False,
               mix_encoding=False, verbose=0, explain_level=0)
    a.fit(X, y)
    assert not (root/'errors.md').exists()
    model = a._models[0]
    audit = json.loads((root/model.get_name()/'nested-validation.json').read_text())
    assert len(audit['inner_scores']) == 2
    for fold, score in enumerate(audit['inner_scores']):
        inner = json.loads((root/model.get_name()/f'outer_{fold}/inner/framework.json').read_text())
        assert score == pytest.approx(float(inner['final_loss']), rel=1e-12, abs=1e-12)
