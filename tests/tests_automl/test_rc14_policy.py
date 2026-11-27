"""Regression coverage for RC14's selection policy and retained RC13 fixes."""
import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from sklearn.datasets import make_classification

from supervised import AutoML
from supervised.ensemble import Ensemble
from supervised.preprocessing.preprocessing import Preprocessing


@pytest.mark.parametrize('rows, expected', [(999, 1), (1000, 2), (5000, 3),
                                           (10000, 4), (20000, 5), (20001, 8)])
def test_compete_family_limit_reaches_greedy_selection(tmp_path, monkeypatch, rows, expected):
    # Every same-family configuration contributes a complementary prediction.
    index = pd.RangeIndex(8)
    target = pd.DataFrame({'target': np.full(8, 1 / 8)}, index=index)
    oofs = {str(i): pd.DataFrame({'prediction': p}, index=index)
            for i, p in enumerate(np.eye(8))}
    models = {n: SimpleNamespace(get_name=lambda n=n: n, get_type=lambda: 'LightGBM',
                                get_final_loss=lambda: 1.)
              for n in oofs}
    def predictions(ensemble, *args):
        ensemble.models_map = models
        return oofs, target, None, None
    monkeypatch.setattr(Ensemble, 'get_oof_matrix', predictions)
    monkeypatch.setattr(Ensemble, 'get_additional_metrics', lambda self: {})
    monkeypatch.setattr(Ensemble, 'save', lambda *args: None)
    automl = AutoML(mode='Compete', results_path=str(tmp_path / 'models'), verbose=0)
    automl._mode = 'Compete'
    automl._results_path = str(tmp_path / 'models')
    (tmp_path / 'models').mkdir()
    automl._eval_metric, automl._ml_task = 'mse', 'regression'
    automl._train_ensemble = True
    automl._ensemble_family_policy = Ensemble.family_policy_for_rows(rows)
    automl._models = list(models.values())
    monkeypatch.setattr(automl, 'keep_model', lambda *args: None)
    monkeypatch.setattr(automl, '_save_model_blueprint', lambda *args: None)
    assert automl.ensemble_step()
    e = automl.ensemble
    assert e.min_new_model_improvement == .01
    assert len(e.selection_history) == 30
    assert len(e.selected_models) == expected
    assert set(e.best_algs) == set(list(oofs)[:expected])
    assert e.candidate_filter['training_rows'] == rows
    if expected == 8:
        np.testing.assert_allclose(e.total_best_sum, target, atol=1e-12)


@pytest.mark.parametrize('mode', ['Compete', 'Perform'])
def test_explicit_repeats_keep_seed_policy_and_reload(tmp_path, mode):
    X, y = make_classification(n_samples=80, n_features=4, random_state=7)
    X = pd.DataFrame(X)
    path = tmp_path / 'models'
    automl = AutoML(results_path=str(path), mode=mode, algorithms=['Decision Tree', 'Linear'],
                   total_time_limit=None, eval_metric='auc', n_jobs=1, verbose=0,
                   validation_strategy=dict(validation_type='kfold', k_folds=2, repeats=2,
                                            shuffle=True, stratify=True, random_seed=1906),
                   start_random_models=1, hill_climbing_steps=0, stack_models=False,
                   golden_features=False, features_selection=False, feature_discovery=False,
                   kmeans_features=False, mix_encoding=False, boost_on_errors=False, explain_level=0)
    automl.fit(X, y)
    policy = None
    assert automl._ensemble_family_policy == policy
    for filename in ['params.json', 'progress.json']:
        assert json.loads((path / filename).read_text())['ensemble_family_policy'] == policy
    saved_ensemble = json.loads((path / 'Ensemble' / 'ensemble.json').read_text())
    assert saved_ensemble['candidate_filter'] is None
    assert saved_ensemble['family_policy'] == policy
    reloaded = AutoML(results_path=str(path))
    reloaded.load(str(path))
    assert reloaded._ensemble_family_policy == policy
    reloaded.load_progress()
    assert reloaded._ensemble_family_policy == policy
    ensemble = Ensemble.load(str(path), 'Ensemble', {m.get_name(): m for m in automl._models})
    assert ensemble.candidate_filter == saved_ensemble['candidate_filter']
    for model in automl._models:
        if model.get_type() == 'Ensemble':
            continue
        base = model.learner_params['seed']
        assert len(model.learners) == 4
        for i, learner in enumerate(model.learners):
            assert learner.params['seed'] == base + i // 2
            assert model.preprocessings[i]._params['training_seed'] == base + i // 2
            learner.reload()
            assert learner.model.random_state == base + i // 2
    np.testing.assert_allclose(automl.predict_proba(X), AutoML(results_path=str(path)).predict_proba(X))
    # Older interrupted runs retain their original unrestricted candidate pool.
    for filename in ['params.json', 'progress.json']:
        metadata = json.loads((path / filename).read_text())
        del metadata['ensemble_family_policy']
        (path / filename).write_text(json.dumps(metadata))
    reloaded.load(str(path))
    assert reloaded._ensemble_family_policy is None
    reloaded.load_progress()
    assert reloaded._ensemble_family_policy is None


def test_golden_features_seeded_paths_and_reload(tmp_path):
    X, y = make_classification(n_samples=100, n_features=4, n_informative=3,
                               n_redundant=0, random_state=7)
    X = pd.DataFrame(X, columns=list('abcd')); y = pd.Series(y)
    paths = []
    for repeat, seed in [(0, 1234), (1, 1235)]:
        params = dict(training_seed=seed, golden_features=dict(results_path=str(tmp_path),
                      ml_task='binary_classification', features_count=2, n_jobs=1))
        preprocessing = Preprocessing(params, model_name='candidate', k_fold=0,
                                      repeat=repeat, results_path=str(tmp_path))
        transformed, _, _ = preprocessing.fit_and_transform(X.copy(), y.copy())
        path = tmp_path / 'golden_seeded' / 'candidate' / f'repeat_{repeat}_fold_0_seed_{seed}' / 'golden_features.json'
        assert path.exists()
        assert json.loads(path.read_text())['random_state'] == seed
        paths.append(path)
        loaded = Preprocessing()
        loaded.from_json(preprocessing.to_json(), str(tmp_path))
        restored, _, _ = loaded.transform(X.copy(), y.copy())
        pd.testing.assert_frame_equal(transformed, restored)
    assert paths[0] != paths[1]
