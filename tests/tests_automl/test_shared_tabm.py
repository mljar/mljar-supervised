import importlib.util
import json
import shutil
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from sklearn.datasets import make_classification, make_regression

from supervised import AutoML
from supervised.algorithms.tabm import validate_options
from supervised.model_framework import ModelFramework
from supervised.shared_tabm import SharedTabMSelection
from supervised.utils.metric import Metric
from supervised.utils.validation_scores import mean_fold_score

optional = pytest.mark.skipif(importlib.util.find_spec('pytabkit') is None, reason='optional backend')


def automl(root, task, **options):
    validation = options.pop('validation', dict(validation_type='kfold', k_folds=2, repeats=2,
                                               shuffle=True, stratify=task != 'regression'))
    return AutoML(results_path=str(root), mode='Compete', algorithms=['TabM'], ml_task=task,
                  eval_metric='rmse' if task == 'regression' else ('auc' if task == 'binary_classification' else 'logloss'),
                  total_time_limit=120, train_ensemble=False, stack_models=False, explain_level=0,
                  golden_features=False, kmeans_features=False, feature_discovery=False,
                  features_selection=False, boost_on_errors=False, mix_encoding=False,
                  start_random_models=1, hill_climbing_steps=0, n_jobs=1, verbose=0,
                  validation_strategy=validation,
                  custom_params={'tabm': dict(device='cpu', n_epochs=4, patience=0, d_block=64, **options)})


def test_options():
    validate_options({'shared_checkpoint_selection': True, 'checkpoint_interval': 1})
    for value in [0, -1, True, 1.5]:
        with pytest.raises(ValueError, match='checkpoint_interval'):
            validate_options({'checkpoint_interval': value})
    with pytest.raises(ValueError, match='boolean'):
        validate_options({'shared_checkpoint_selection': 'yes'})


def test_one_epoch_is_selected_from_all_repeats_not_individually(tmp_path):
    selection = SharedTabMSelection(tmp_path, Metric({'name': 'rmse'}))
    learners = []
    for index in range(4):
        uid = str(index)
        folder = selection.cache / uid
        folder.mkdir()
        for epoch in [1, 2, 3]:
            (folder / f'epoch_{epoch:04d}.pt').touch()
        selection.folds.append(dict(uid=uid, checkpoints=[1, 2, 3]))
        learners.append(SimpleNamespace(uid=uid, model=None, model_file_path=str(tmp_path / uid), reload=lambda: None))
    # Repeat 1 prefers epoch 1; repeat 2 prefers epoch 3. Their shared mean
    # prefers epoch 2, which is not either repeat's individual optimum.
    curves = [[0, 2, 8], [0, 2, 8], [8, 2, 0], [8, 2, 0]]
    selection._frames = lambda epoch, early: {
        str(i): pd.DataFrame({'target': [0., 0.], 'prediction': [curve[epoch-1]] * 2})
        for i, curve in enumerate(curves)}
    class Selected(Exception):
        pass
    def capture(model, path):
        assert path.name == 'epoch_0002.pt'
        raise Selected
    selection.restore_checkpoint = capture
    framework = SimpleNamespace(_expected_folds=4, learners=learners, params={},
                                callbacks=SimpleNamespace(get=lambda name: SimpleNamespace(target_columns=['target'])))
    try:
        with pytest.raises(Selected):
            selection.finalize(framework)
    finally:
        selection.close()


@optional
@pytest.mark.parametrize('task', ['binary_classification', 'multiclass_classification', 'regression'])
def test_shared_predictions_complete_schedule_and_portable_reload(tmp_path, task):
    if task == 'regression':
        X, y = make_regression(n_samples=90, n_features=4, random_state=12)
        y = 1000 + 20 * y
    else:
        X, y = make_classification(n_samples=90, n_features=4, n_informative=3, n_redundant=0,
                                   n_classes=3 if task.startswith('multi') else 2, random_state=12)
    X = pd.DataFrame(X, columns=list('abcd'))
    X['category'] = pd.Series(np.where(X.a > 0, 'a', 'b'), dtype='category')
    X.loc[::13, 'b'] = np.nan
    root = tmp_path / 'original'
    model = automl(root, task)
    model.fit(X, y)
    before = model.predict_all(X)
    assert model._models
    for candidate in model._models:
        path = root / candidate.get_name()
        report = json.loads((path / 'shared_tabm.json').read_text())
        assert len(report['folds']) == 4
        assert [r['epoch'] for r in report['scores']] == [1, 2, 3, 4]
        metric = candidate.get_metric()
        best = min(report['scores'], key=lambda r: (-r['mean_fold_score'] if metric.is_negative() else r['mean_fold_score'], r['epoch']))
        assert report['selected_epoch'] == best['epoch']
        loaded = ModelFramework.load(str(root), candidate.get_name())
        frames = loaded.get_validation_predictions()
        cols = [c for c in frames if 'prediction' in c]
        for i, learner in enumerate(loaded.learners):
            repeat, fold = divmod(i, 2)
            indices = np.load(root / f'folds/fold_{fold}_repeat_{repeat}_validation_indices.npy')
            prep = loaded.preprocessings[i]
            xp, _, _ = prep.transform(X.iloc[indices].copy(), None)
            actual = np.asarray(prep.inverse_scale_target(learner.predict(xp))).reshape(len(indices), -1)
            expected = frames.xs(i, level='validation_fold').loc[indices, cols]
            np.testing.assert_allclose(actual, expected, rtol=1e-6, atol=1e-6)
            assert learner.training_info['best_epoch'] == report['selected_epoch']
            assert learner.training_info['completed_epochs'] == 4  # patience=0 did not truncate
            assert learner.training_info['stop_reason'] == 'max_epochs'
            assert learner.model._checkpoint_directory is None
            assert 'checkpoint_directory' not in learner.model.cv_alg_interface_.config
            learner.unload()
        pred = frames[cols[0]] if len(cols) == 1 else frames[cols]
        assert loaded.get_final_loss() == pytest.approx(mean_fold_score(metric, frames.target, pred))
        assert json.loads((path / 'training_completion.json').read_text())['status'] == 'trained'
    assert not list(root.rglob('.tabm-*'))
    moved = tmp_path / 'moved'
    shutil.move(root, moved)
    np.testing.assert_allclose(before, AutoML(results_path=str(moved)).predict_all(X), rtol=1e-6, atol=1e-6)


@optional
@pytest.mark.parametrize('split', [False, True])
def test_opt_out_and_holdout(tmp_path, split):
    X, y = make_regression(n_samples=70, n_features=3, random_state=9)
    options = {'validation': dict(validation_type='split', train_ratio=.8)} if split else {'shared_checkpoint_selection': False}
    model = automl(tmp_path / 'model', 'regression', **options)
    model.fit(pd.DataFrame(X), y)
    assert model._models
    assert not list(tmp_path.rglob('shared_tabm.json'))
    assert not list(tmp_path.rglob('epoch_*.pt'))


@optional
@pytest.mark.parametrize('failure', ['missing_checkpoint', 'restore'])
def test_restore_failure_never_publishes_partial_selection(tmp_path, monkeypatch, failure):
    import hashlib
    from supervised.algorithms import _tabm_backend as backend
    original = SharedTabMSelection.finalize
    def fail(selection, framework):
        before = {Path(l.model_file_path): hashlib.sha256(Path(l.model_file_path).read_bytes()).digest()
                  for l in framework.learners}
        if failure == 'missing_checkpoint':
            next(selection.cache.glob('*/epoch_*.pt')).unlink()
            return original(selection, framework)
        restore, calls = backend.restore_checkpoint, 0
        def broken(*args):
            nonlocal calls
            calls += 1
            if calls == 2:
                raise RuntimeError('injected restore failure')
            return restore(*args)
        with monkeypatch.context() as patch:
            patch.setattr(backend, 'restore_checkpoint', broken)
            try:
                return original(selection, framework)
            finally:
                assert all(hashlib.sha256(p.read_bytes()).digest() == h for p, h in before.items())
    monkeypatch.setattr(SharedTabMSelection, 'finalize', fail)
    X, y = make_regression(n_samples=70, n_features=3, random_state=9)
    with pytest.raises(Exception):
        automl(tmp_path / 'model', 'regression').fit(pd.DataFrame(X), y)
    assert not list(tmp_path.rglob('shared_tabm.json'))
    assert not list(tmp_path.rglob('.tabm-*'))
    reports = list(tmp_path.rglob('training_completion.json'))
    assert reports and all(json.loads(p.read_text())['status'] == 'not_trained' for p in reports)
