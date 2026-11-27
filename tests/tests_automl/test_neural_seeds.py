import copy
import importlib.util
import json
import shutil
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from sklearn.datasets import make_classification, make_regression

from supervised import AutoML
from supervised.callbacks.early_stopping import EarlyStopping
from supervised.model_framework import ModelFramework
from supervised.utils.utils import Store, dump_data
from supervised.utils.validation_scores import average_seed_frames, mean_fold_score


@pytest.mark.parametrize("algorithm", ["RealMLP", "TabM", "LightGBM"])
@pytest.mark.parametrize("case", ["small", "rare_class", "large", "holdout", "explicit"])
def test_automatic_seed_policy(algorithm, case):
    model = AutoML(mode="Compete", validation_strategy={} if case == "explicit" else "auto")
    model._mode, model._ml_task = "Compete", "binary_classification"
    y = pd.Series([0] * (6000 if case in ("large", "rare_class") else 100) + [1] * (100 if case == "rare_class" else 300))
    model._configure_auto_cv(y)
    strategy = dict(validation_type="kfold", k_folds=5, repeats=5)
    if case == "holdout":
        strategy = dict(validation_type="split")
    if case == "large":
        strategy = dict(validation_type="kfold", k_folds=10)
    params = dict(learner=dict(model_type=algorithm), validation_strategy=strategy)
    model._configure_neural_seeds(params)
    assert params["neural_seed_count"] == 1


def test_seed_averaging_preserves_folds_targets_weights_and_alignment():
    frames = [pd.DataFrame(dict(target=[0, 1], prediction=p, sample_weight=[2., 3.]), index=[7, 3])
              for p in ([.1, .8], [.3, .7], [.9, .2], [.5, .6], [.2, .7], [.4, .8])]
    averaged = average_seed_frames(frames, 3)
    assert len(averaged) == 2
    np.testing.assert_allclose(averaged[0].loc[[7, 3], 'prediction'], [.4, 1.7/3])
    pd.testing.assert_frame_equal(averaged[0][['target', 'sample_weight']], frames[0][['target', 'sample_weight']].sort_index())
    broken = copy.deepcopy(frames)
    broken[2].loc[7, 'target'] = 1
    with pytest.raises(ValueError, match='targets'):
        average_seed_frames(broken, 3)
    with pytest.raises(ValueError, match='complete'):
        average_seed_frames(frames[:-1], 3)


@pytest.mark.skipif(importlib.util.find_spec('pytabkit') is None, reason='optional backend')
@pytest.mark.parametrize('algorithm', ['RealMLP', 'TabM'])
@pytest.mark.parametrize('task', ['binary_classification', 'multiclass_classification', 'regression'])
def test_three_seeds_shared_epochs_predictions_and_portable_reload(tmp_path, algorithm, task):
    if task == 'regression':
        X, y = make_regression(n_samples=48, n_features=4, random_state=2)
    else:
        X, y = make_classification(n_samples=48, n_features=4, n_informative=3, n_redundant=0,
                                   n_classes=3 if task.startswith('multi') else 2, random_state=2)
    X = pd.DataFrame(X, columns=list('abcd'))
    root = tmp_path / 'run'; root.mkdir()
    store = Store()
    xp, yp = str(root/'X.data'), str(root/'y.data')
    dump_data(xp, X, store=store); dump_data(yp, pd.DataFrame({'target': y}), store=store)
    metric = 'rmse' if task == 'regression' else ('auc' if task.startswith('binary') else 'logloss')
    params = dict(name='network', ml_task=task, explain_level=0, additional={},
        neural_seed_count=3, preprocessing=dict(columns_preprocessing={},
            target_preprocessing=['categorical_to_int'] if task == 'multiclass_classification' else [], ml_task=task),
        learner=dict(model_type=algorithm, ml_task=task, seed=9, n_jobs=1, device='cpu',
                     n_epochs=4, checkpoint_interval=2, eval_metric_name=metric),
        validation_strategy=dict(validation_type='kfold', k_folds=2, repeats=2, shuffle=True,
                                 stratify=task != 'regression', random_seed=1906,
                                 X_path=xp, y_path=yp, results_path=str(root)))
    (root/'network').mkdir()
    mf = ModelFramework(params, [EarlyStopping({'metric': {'name': metric}})], data_store=store)
    mf.train(str(root), 'network'); mf.save(str(root), 'network')
    assert len(mf.learners) == 12
    assert len({l.name for l in mf.learners}) == 12
    assert [l.params['seed'] for l in mf.learners] == [seed for seed in range(9, 15) for _ in range(2)]
    completion = json.loads((root/'network/training_completion.json').read_text())
    assert completion['status'] == 'trained' and completion['completed_folds'] == completion['expected_folds'] == 12
    validation = mf.get_validation_predictions()
    assert validation.index.get_level_values('validation_fold').nunique() == 4
    predcols = [c for c in validation if 'prediction' in c]
    all_predictions = []
    for s in range(3):
        group_seed = 9 + 2 * s
        assert mf.params['neural_seed_reports'][s]['seed'] == group_seed
        report = json.loads((root/f'network/shared_{algorithm.lower()}_seed_{group_seed}.json').read_text())
        best = min(report['scores'], key=lambda r: (-r['mean_fold_score'] if metric == 'auc' else r['mean_fold_score'], r['epoch']))
        assert report['selected_epoch'] == best['epoch']
        assert len(report['folds']) == 4
    for fold_idx in range(4):
        repeat, fold = divmod(fold_idx, 2)
        indices = np.load(root/f'folds/fold_{fold}_repeat_{repeat}_validation_indices.npy')
        seed_predictions = []
        for s in range(3):
            i = s*4 + fold_idx
            learner, prep = mf.learners[i], mf.preprocessings[i]
            xp, _, _ = prep.transform(X.iloc[indices].copy(), None)
            seed_predictions.append(np.asarray(prep.inverse_scale_target(learner.predict(xp))).reshape(len(indices), -1))
            assert learner.training_info['selected_epoch'] == mf.params['neural_seed_reports'][s]['selected_epoch']
            learner.unload()
        expected = validation.xs(fold_idx, level='validation_fold').loc[indices, predcols]
        np.testing.assert_allclose(np.mean(seed_predictions, axis=0), expected, rtol=1e-6, atol=1e-6)
    pred = validation[predcols[0]] if len(predcols) == 1 else validation[predcols]
    assert mf.get_final_loss() == pytest.approx(mean_fold_score(mf.get_metric(), validation.target, pred))
    before = mf.predict(X)
    for learner, prep in zip(mf.learners, mf.preprocessings):
        xp, _, _ = prep.transform(X.copy(), None)
        all_predictions.append(np.asarray(prep.inverse_scale_target(learner.predict(xp))))
        learner.unload()
    expected = mf.preprocessings[0].prepare_target_labels(np.mean(all_predictions, axis=0))
    pd.testing.assert_frame_equal(before, expected, check_dtype=False, check_exact=False, rtol=1e-6, atol=1e-6)
    moved = tmp_path/'moved'; shutil.move(root, moved)
    loaded = ModelFramework.load(str(moved), 'network')
    pd.testing.assert_frame_equal(before, loaded.predict(X), check_dtype=False, check_exact=False, rtol=1e-6, atol=1e-6)
    pd.testing.assert_frame_equal(validation, loaded.get_validation_predictions(), check_dtype=False, check_exact=False)
    assert not list(moved.rglob('epoch_*.pt'))


def test_training_estimate_counts_all_seeds_and_rejects_different_shapes():
    model = AutoML(mode='Compete')
    model._validation_strategy = dict(k_folds=5, repeats=5)
    params = dict(learner=dict(model_type='RealMLP', n_hidden_layers=2, hidden_width=64, lr=.04),
                  validation_strategy=model._validation_strategy, neural_seed_count=3)
    previous = copy.deepcopy(params)
    previous['learner']['lr'] = .01
    previous['training_completion'] = dict(status='trained', expected_folds=25)
    model._models = [SimpleNamespace(get_type=lambda: 'RealMLP', params=previous, get_train_time=lambda: 100)]
    assert model._neural_training_estimate(params) == pytest.approx(360)
    params['learner']['hidden_width'] = 128
    assert model._neural_training_estimate(params) is None


@pytest.mark.skipif(importlib.util.find_spec('pytabkit') is None, reason='optional backend')
def test_interrupted_seed_group_never_becomes_a_completed_candidate(tmp_path, monkeypatch):
    from tests.tests_automl.test_shared_tabm import automl
    from supervised.tuner.fold_budget import FoldBudget
    from supervised.exceptions import BudgetExceededError
    original = FoldBudget.check
    def stop_on_second_seed(budget, expected):
        if len(budget.folds) == 4:
            assert expected == 12
            raise BudgetExceededError('Injected between-seed interruption', phase='between_folds')
        return original(budget, expected)
    monkeypatch.setattr(FoldBudget, 'check', stop_on_second_seed)
    model = automl(tmp_path/'model', 'regression')
    monkeypatch.setattr(model, '_configure_neural_seeds', lambda params: params.update(neural_seed_count=3))
    X, y = make_regression(n_samples=40, n_features=3, random_state=1)
    with pytest.raises(Exception):
        model.fit(pd.DataFrame(X), y)
    assert not model._models
    reports = list(tmp_path.rglob('training_completion.json'))
    assert reports
    for path in reports:
        report = json.loads(path.read_text())
        assert report['status'] == 'not_trained'
        assert report['completed_folds'] == 4 and report['expected_folds'] == 12
    assert not list(tmp_path.rglob('epoch_*.pt'))


@pytest.mark.skipif(importlib.util.find_spec('pytabkit') is None, reason='optional backend')
@pytest.mark.parametrize("algorithm", ["RealMLP", "TabM"])
def test_auto_small_data_trains_8_learners_with_ensemble_threshold(tmp_path, algorithm):
    X, y = make_classification(n_samples=60, n_features=4, n_informative=3, n_redundant=0, random_state=7)
    model = AutoML(results_path=str(tmp_path/'model'), mode='Compete', algorithms=[algorithm, 'Linear'],
                   eval_metric='auc', total_time_limit=None, validation_strategy='auto', explain_level=0,
                   start_random_models=1, hill_climbing_steps=0, golden_features=False,
                   kmeans_features=False, feature_discovery=False, features_selection=False,
                   boost_on_errors=False, mix_encoding=False, n_jobs=1, verbose=0,
                   custom_params={algorithm.lower(): dict(device='cpu', n_epochs=2, checkpoint_interval=1)})
    model.fit(pd.DataFrame(X), y)
    neural = [m for m in model._models if m.get_type() == algorithm]
    assert neural and all(len(m.learners) == 8 and m.params['neural_seed_count'] == 1 for m in neural)
    assert model._validation_strategy['k_folds'] == 8
    assert model._validation_strategy.get('repeats', 1) == 1
    assert model.ensemble.max_models is None
    assert model.ensemble.min_new_model_improvement == .01
    ensemble_json = json.loads((tmp_path/'model/Ensemble/ensemble.json').read_text())
    assert ensemble_json['max_models'] is None
    assert ensemble_json['min_new_model_improvement'] == .01
    assert len(ensemble_json['selection_history']) == 30
    assert not model._stack_models
    before = model.predict_all(pd.DataFrame(X))
    np.testing.assert_allclose(before, AutoML(results_path=str(tmp_path/'model')).predict_all(pd.DataFrame(X)), rtol=1e-6, atol=1e-6)
