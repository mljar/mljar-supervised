from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from supervised.ensemble import Ensemble


def fit_ensemble(monkeypatch, oofs, y, is_stacked):
    ensemble = Ensemble(
        optimize_metric="mse", ml_task="regression", is_stacked=is_stacked, min_new_model_improvement=0.0
    )
    ensemble.models_map = {
        name: SimpleNamespace(get_name=lambda name=name: name) for name in oofs
    }
    monkeypatch.setattr(ensemble, "get_additional_metrics", lambda: {})
    ensemble.fit(oofs, y)
    return ensemble


@pytest.mark.parametrize("is_stacked", [False, True])
def test_selection_stops_at_thirty_rounds_with_more_candidates(monkeypatch, is_stacked):
    # Every additional distinct model improves the mean. Without the round
    # limit, all 31 models would be selected and the ensemble would be exact.
    predictions = np.eye(31)
    oofs = {
        f"model_{i}": pd.DataFrame({"prediction": prediction})
        for i, prediction in enumerate(predictions)
    }
    y = np.full(31, 1.0 / 31)
    ensemble = fit_ensemble(monkeypatch, oofs, y, is_stacked)

    assert len(ensemble.best_algs) == 30
    assert len(ensemble.selected_models) == 30
    assert len(ensemble.models_map) == len(oofs) == 31
    assert ensemble.best_loss > 0
    expected = np.mean([oofs[name].values for name in ensemble.best_algs], axis=0)
    np.testing.assert_allclose(ensemble.total_best_sum, expected)


@pytest.mark.parametrize("is_stacked", [False, True])
def test_thirty_rounds_refine_weights_with_only_two_candidates(monkeypatch, is_stacked):
    oofs = {
        "zero": pd.DataFrame({"prediction": np.zeros(4)}),
        "one": pd.DataFrame({"prediction": np.ones(4)}),
    }
    y = np.full(4, 1.0 / 30)
    ensemble = fit_ensemble(monkeypatch, oofs, y, is_stacked)

    repeats = {
        selected["model"].get_name(): selected["repeat"]
        for selected in ensemble.selected_models
    }
    assert repeats == {"zero": 29, "one": 1}
    np.testing.assert_allclose(ensemble.total_best_sum.values.ravel(), y)
    assert ensemble.best_loss == pytest.approx(0)


@pytest.mark.parametrize("is_stacked", [False, True])
def test_selection_keeps_the_earliest_best_combination(monkeypatch, is_stacked):
    oofs = {
        "zero": pd.DataFrame({"prediction": np.zeros(4)}),
        "one": pd.DataFrame({"prediction": np.ones(4)}),
    }
    ensemble = fit_ensemble(monkeypatch, oofs, np.zeros(4), is_stacked)

    assert ensemble.best_algs == ["zero"]
    assert ensemble.selected_models[0]["repeat"] == 1
    np.testing.assert_array_equal(ensemble.total_best_sum, np.zeros((4, 1)))


@pytest.mark.parametrize('is_stacked', [False, True])
@pytest.mark.parametrize('delta', [0., -2e-13, 2e-13])
def test_tied_trial_prefers_existing_member_over_earlier_new_candidate(monkeypatch, is_stacked, delta):
    # The new candidate comes first but loses individually. In round two,
    # adding it ties repeating the existing member (including float noise).
    oofs = {'new': pd.DataFrame({'prediction': [-1., 2. + delta]}),
            'existing': pd.DataFrame({'prediction': [1., 0.]})}
    ensemble = fit_ensemble(monkeypatch, oofs, np.zeros(2), is_stacked)
    assert [entry['model'] for entry in ensemble.selection_history[:2]] == ['existing', 'existing']


def test_explicit_unregularized_selection_accepts_gain_below_point_one_percent(monkeypatch):
    eps = np.sqrt(.0002)
    oofs = {'a': pd.DataFrame({'prediction': [1., eps]}),
            'b': pd.DataFrame({'prediction': [1., -eps]})}
    ensemble = fit_ensemble(monkeypatch, oofs, np.zeros(2), False)
    assert len(ensemble.selected_models) == 2
    assert 0 < ensemble.selection_history[1]['relative_improvement'] < .001
    assert not any(entry['rejected_new_members'] for entry in ensemble.selection_history)


def test_real_improvement_wins_over_existing_member(monkeypatch):
    oofs = {'new': pd.DataFrame({'prediction': [-1., 2. - 1e-8]}),
            'existing': pd.DataFrame({'prediction': [1., 0.]})}
    ensemble = fit_ensemble(monkeypatch, oofs, np.zeros(2), False)
    assert [entry['model'] for entry in ensemble.selection_history[:2]] == ['existing', 'new']


@pytest.mark.parametrize("cap", [1, 2, 5])
def test_distinct_model_cap_still_allows_thirty_weight_updates(monkeypatch, cap):
    oofs = {f"model_{i}": pd.DataFrame({"prediction": p}) for i, p in enumerate(np.eye(8))}
    ensemble = Ensemble(optimize_metric="mse", ml_task="regression", max_models=cap)
    ensemble.models_map = {name: SimpleNamespace(get_name=lambda name=name: name) for name in oofs}
    monkeypatch.setattr(ensemble, "get_additional_metrics", lambda: {})
    ensemble.fit(oofs, np.full(8, 1/8))
    assert len(ensemble.selected_models) == cap
    assert len(ensemble._scores) == 30
    assert len(set(ensemble.best_algs)) <= cap
    expected = np.mean([oofs[name].values for name in ensemble.best_algs], axis=0)
    np.testing.assert_allclose(ensemble.total_best_sum, expected)


def test_cap_does_not_limit_weight_refinement(monkeypatch):
    ensemble = Ensemble(optimize_metric="mse", ml_task="regression", max_models=2)
    oofs = {"zero": pd.DataFrame({"prediction": np.zeros(4)}), "one": pd.DataFrame({"prediction": np.ones(4)})}
    ensemble.models_map = {name: SimpleNamespace(get_name=lambda name=name: name) for name in oofs}
    monkeypatch.setattr(ensemble, "get_additional_metrics", lambda: {})
    ensemble.fit(oofs, np.full(4, 1/30))
    assert len(ensemble.best_algs) == 30
    assert ensemble.best_algs.count("one") == 1
    assert ensemble.best_loss == pytest.approx(0)


@pytest.mark.parametrize('threshold', [-1, 1.01, float('nan'), float('inf'), True, None, '0.005'])
def test_invalid_new_member_threshold(threshold):
    with pytest.raises(ValueError):
        Ensemble(min_new_model_improvement=threshold)


@pytest.mark.parametrize('metric,previous,current,expected', [
    ('auc', -.8, -.801, .005),
    ('rmse', 4., 3.98, .005),
    ('logloss', .2, .199, .005),
    ('r2', -.8, -.801, .005),
    ('mse', 0., 0., 0.),
    ('auc', -.8, -.799, 0.),
])
def test_relative_error_scale(metric, previous, current, expected):
    ensemble = Ensemble(optimize_metric=metric)
    assert ensemble.relative_improvement(previous, current) == pytest.approx(expected)


def fit_regularized(monkeypatch, oofs, y, threshold):
    ensemble = Ensemble(optimize_metric='mse', ml_task='regression',
                        min_new_model_improvement=threshold)
    ensemble.models_map = {n: SimpleNamespace(get_name=lambda n=n: n, _name=n) for n in oofs}
    monkeypatch.setattr(ensemble, 'get_additional_metrics', lambda: {})
    ensemble.fit(oofs, y)
    return ensemble


@pytest.mark.parametrize('threshold,members', [(.001, 2), (.005, 1)])
def test_small_marginal_gain_requires_threshold(monkeypatch, threshold, members):
    # Averaging removes a small opposing error, improving MSE by about 0.2%.
    eps = np.sqrt(.002)
    oofs = {'a': pd.DataFrame({'prediction': [1., eps]}),
            'b': pd.DataFrame({'prediction': [1., -eps]})}
    ensemble = fit_regularized(monkeypatch, oofs, [0., 0.], threshold)
    assert len(ensemble.selected_models) == members
    assert len(ensemble.selection_history) == 30
    if members == 1:
        assert all('b' in h['rejected_new_members'] for h in ensemble.selection_history[1:])


def test_regularization_does_not_cap_distinct_models(monkeypatch):
    oofs = {f'model_{i}': pd.DataFrame({'prediction': p}) for i, p in enumerate(np.eye(8))}
    ensemble = fit_regularized(monkeypatch, oofs, np.full(8, 1/8), .005)
    assert len(ensemble.selected_models) == 8
    assert ensemble.best_loss == pytest.approx(0)


def test_regularization_allows_weight_refinement(monkeypatch):
    oofs = {'zero': pd.DataFrame({'prediction': np.zeros(4)}),
            'one': pd.DataFrame({'prediction': np.ones(4)})}
    ensemble = fit_regularized(monkeypatch, oofs, np.full(4, .1), .5)
    assert ensemble.best_loss == pytest.approx(0)
    assert len(ensemble.best_algs) == 10
    assert ensemble.best_algs.count('one') == 1


def test_new_member_must_beat_existing_weight_update(monkeypatch):
    # Replay each admission against actual predictions, independently of history.
    rng = np.random.default_rng(13)
    y = rng.normal(size=30)
    oofs = {str(i): pd.DataFrame({'prediction': y + rng.normal(size=30)}) for i in range(12)}
    ensemble = fit_regularized(monkeypatch, oofs, y, .05)
    total = np.zeros(30)
    used = set()
    best = float('inf')
    for step, entry in enumerate(ensemble.selection_history, 1):
        scores = {n: np.mean((y - (total + p.prediction.to_numpy())/step)**2) for n, p in oofs.items()}
        if used:
            reference = min(best, *(scores[n] for n in used))
            assert entry['reference_loss'] == pytest.approx(reference)
            if entry['model'] not in used:
                assert (reference - scores[entry['model']])/reference >= .05
        selected = entry['model']
        total += oofs[selected].prediction.to_numpy()
        used.add(selected)
        best = min(best, scores[selected])
    assert len(used) > 1


def test_load_preserves_threshold_and_legacy_default(tmp_path):
    import json
    folder = tmp_path / 'Ensemble'
    folder.mkdir()
    metadata = dict(optimize_metric='mse', ml_task='regression', final_loss=.1,
                    selected_models=[], min_new_model_improvement=.005,
                    selection_history=[{'round': 1, 'model': 'a'}])
    path = folder / 'ensemble.json'
    path.write_text(json.dumps(metadata))
    loaded = Ensemble.load(str(tmp_path), 'Ensemble', {})
    assert loaded.min_new_model_improvement == .005
    assert loaded.selection_history == metadata['selection_history']
    del metadata['min_new_model_improvement'], metadata['selection_history']
    metadata['max_models'] = 5
    path.write_text(json.dumps(metadata))
    legacy = Ensemble.load(str(tmp_path), 'Ensemble', {})
    assert legacy.min_new_model_improvement == 0
    assert legacy.max_models == 5
    assert legacy.selection_history == []
    assert legacy.family_policy is None
    assert legacy.candidate_filter is None
