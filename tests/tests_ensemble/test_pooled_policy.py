import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from supervised import AutoML
from supervised.ensemble import Ensemble
from supervised.utils.validation_scores import collect_fold_predictions, average_fold_predictions, mean_fold_score


def fit(monkeypatch, frames, metric='rmse', aggregation='pooled_oof'):
    ensemble = Ensemble(metric, 'binary_classification' if metric == 'auc' else 'regression',
                        validation_score_aggregation=aggregation)
    models = [SimpleNamespace(get_name=lambda n=n: n,
        get_validation_predictions=lambda f=f: f.copy()) for n, f in frames.items()]
    monkeypatch.setattr(ensemble, 'get_additional_metrics', lambda: {})
    oofs, target, weights, sensitive = ensemble.get_oof_matrix(models)
    ensemble.fit(oofs, target, weights, sensitive)
    return ensemble


def test_pooled_rmse_changes_first_choice_and_keeps_fold_artifacts(monkeypatch):
    index = pd.MultiIndex.from_tuples([(0, 0), (0, 1), (1, 2), (1, 3)],
                                    names=['validation_fold', 'validation_row'])
    a = pd.DataFrame({'target': 0., 'prediction': [0., 0., 4., 4.]}, index=index)
    b = a.copy(); b['prediction'] = 2.5
    e = fit(monkeypatch, {'mean_fold_winner': a, 'pooled_winner': b})
    assert e.min_new_model_improvement == .01
    assert mean_fold_score(e.metric, a.target, a[['prediction']]) == 2.
    assert e.selection_history[0]['model'] == 'pooled_winner'
    assert e.selection_history[0]['selected_loss'] == 2.5
    assert len(e.get_validation_predictions()) == 4
    pooled = e.get_out_of_folds()
    assert e.best_loss == pytest.approx(e.metric(pooled.target, pooled[['prediction']]))


def test_pooled_auc_scores_cross_fold_pairs_with_weights(monkeypatch):
    a = collect_fold_predictions([
        pd.DataFrame({'target': [0, 1], 'prediction': [.1, .2], 'sample_weight': [1., 2.]}, index=[0, 1]),
        pd.DataFrame({'target': [0, 1], 'prediction': [.8, .9], 'sample_weight': [3., 4.]}, index=[2, 3]),
    ])
    b = a.copy(); b['prediction'] = [.1, .9, .2, .8]
    e = fit(monkeypatch, {'fold_tie_first': a, 'pooled_best': b}, 'auc')
    assert mean_fold_score(e.metric, a.target, a[['prediction']], a.sample_weight) == -1.
    assert e.selection_history[0]['model'] == 'pooled_best'
    assert e.best_loss == -1.


def test_repeated_oof_is_averaged_once_per_row(monkeypatch):
    a = collect_fold_predictions([
        pd.DataFrame({'target': [0., 0.], 'prediction': [4., 4.]}),
        pd.DataFrame({'target': [0., 0.], 'prediction': [-4., -4.]}),
    ])
    b = a.copy(); b['prediction'] = 1.
    e = fit(monkeypatch, {'averaged': a, 'stable': b})
    assert e.best_algs == ['averaged']
    assert e.best_loss == 0.
    assert len(e.get_validation_predictions()) == 4
    assert len(e.get_out_of_folds()) == 2


@pytest.mark.parametrize('gain,accepted', [(.009, False), (.011, True)])
def test_default_one_percent_rmse_admission(monkeypatch, gain, accepted):
    # Equal individual RMSEs; averaging cancels the second residual.
    eps = np.sqrt(1 / (1 - gain)**2 - 1)
    a = pd.DataFrame({'target': [0., 0.], 'prediction': [1., eps]})
    b = a.copy(); b['prediction'] = [1., -eps]
    e = fit(monkeypatch, {'a': a, 'b': b})
    assert (len(e.selected_models) == 2) == accepted
    assert e.selection_history[1]['new_member'] == accepted


def test_final_candidate_comparison_uses_pooled_score():
    automl = AutoML()
    automl._eval_metric = 'rmse'
    candidate = SimpleNamespace(get_selection_loss=lambda: 2.,
        get_out_of_folds=lambda: pd.DataFrame({'target': [0., 0.], 'prediction': [0., 4.]}))
    ensemble = Ensemble('rmse', 'regression', validation_score_aggregation='pooled_oof'); ensemble.best_loss = 2.5
    automl._models = [candidate, ensemble]
    assert automl._final_selection_loss(candidate) == pytest.approx(np.sqrt(8))
    assert automl._final_selection_loss(ensemble) == 2.5
    ensemble.validation_score_aggregation = 'mean_fold'
    assert automl._final_selection_loss(candidate) == 2.


@pytest.mark.parametrize('aggregation', ['mean_fold', 'pooled_oof'])
def test_reload_preserves_saved_policy(tmp_path, aggregation):
    folder = tmp_path/'Ensemble'; folder.mkdir()
    data = dict(optimize_metric='rmse', ml_task='regression', final_loss=1., selected_models=[],
                validation_score_aggregation=aggregation, min_new_model_improvement=.01)
    (folder/'ensemble.json').write_text(json.dumps(data))
    loaded = Ensemble.load(str(tmp_path), 'Ensemble', {})
    assert loaded.validation_score_aggregation == aggregation
    assert loaded.min_new_model_improvement == .01
    if aggregation == 'mean_fold':
        data.pop('validation_score_aggregation')
        data.pop('min_new_model_improvement')
        data['validation_predictions_fname'] = 'Ensemble/folds.csv'
        (folder/'ensemble.json').write_text(json.dumps(data))
        legacy = Ensemble.load(str(tmp_path), 'Ensemble', {})
        assert legacy.validation_score_aggregation == 'mean_fold'
        assert legacy.min_new_model_improvement == 0.


def test_mean_fold_is_default_and_changes_rmse_first_choice(monkeypatch):
    assert Ensemble().validation_score_aggregation == 'mean_fold'
    a = collect_fold_predictions([
        pd.DataFrame({'target': [0., 0.], 'prediction': [0., 0.]}, index=[0, 1]),
        pd.DataFrame({'target': [0., 0.], 'prediction': [4., 4.]}, index=[2, 3]),
    ])
    b = a.copy(); b['prediction'] = 2.5
    e = fit(monkeypatch, {'mean_winner': a, 'pooled_winner': b}, aggregation='mean_fold')
    assert e.selection_history[0]['model'] == 'mean_winner'
    assert e.selection_history[0]['selected_loss'] == 2.
    assert e.min_new_model_improvement == .01
    frame = e.get_validation_predictions()
    assert e.best_loss == pytest.approx(mean_fold_score(e.metric, frame.target, frame[['prediction']]))


def test_mean_auc_ignores_between_fold_score_offsets(monkeypatch):
    a = collect_fold_predictions([
        pd.DataFrame({'target': [0, 1], 'prediction': [.8, .9]}, index=[0, 1]),
        pd.DataFrame({'target': [0, 1], 'prediction': [.1, .2]}, index=[2, 3]),
    ])
    b = a.copy(); b['prediction'] = [.1, .9, .2, .8]
    e = fit(monkeypatch, {'first_perfect': a, 'also_perfect': b}, 'auc', 'mean_fold')
    assert e.best_algs == ['first_perfect']
    assert e.best_loss == -1.
    assert e.metric(a.target, a[['prediction']]) == -.75


@pytest.mark.parametrize('metric', ['logloss', 'mae', 'mse', 'rmse', 'r2'])
def test_mean_scores_weight_folds_equally_including_repeats(monkeypatch, metric):
    # Unequal fold sizes and repeated row IDs distinguish averaging fold scores
    # from pooling rows or averaging predictions before scoring.
    a = collect_fold_predictions([
        pd.DataFrame({'target': [0., 1.], 'prediction': [.1, .9],
                      'sample_weight': [1., 2.]}, index=[0, 1]),
        pd.DataFrame({'target': [0., 1., 0., 1.], 'prediction': [.7, .3, .6, .4],
                      'sample_weight': [3., 1., 1., 2.]}, index=[0, 1, 2, 3]),
    ])
    e = fit(monkeypatch, {'only': a}, metric, 'mean_fold')
    expected = np.mean([e.metric(g.target.to_numpy(), g[['prediction']].to_numpy(),
                                g.sample_weight.to_numpy())
                        for _, g in a.groupby(level='validation_fold')])
    assert e.best_loss == pytest.approx(expected)
    assert len(e.get_validation_predictions()) == 6
    assert len(e.get_out_of_folds()) == 4
