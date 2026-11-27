from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from supervised.ensemble import Ensemble


@pytest.mark.parametrize('rows, limit', [
    (1, 1), (999, 1), (1000, 2), (4999, 2), (5000, 3), (9999, 3),
    (10000, 4), (14999, 4), (15000, 5), (19999, 5), (20000, 5),
    (20001, None), (50000, None), (1000000, None),
])
def test_family_limit_boundaries(rows, limit):
    assert Ensemble.family_policy_for_rows(rows)['max_models_per_family'] == limit


def candidate(family, loss, fair=True):
    return SimpleNamespace(get_type=lambda: family, get_final_loss=lambda: loss,
                           is_fair=lambda: fair)


@pytest.mark.parametrize('metric, losses', [
    ('mse', [0.3, 0.1, 0.1, 0.2]),
    ('auc', [-0.7, -0.9, -0.9, -0.8]),
])
def test_shortlist_ranks_within_family_and_preserves_ties_and_order(metric, losses):
    ensemble = Ensemble(optimize_metric=metric,
                        family_policy=Ensemble.family_policy_for_rows(1000))
    names = ['lgb_bad', 'lgb_GoldenFeatures', 'lgb_tied', 'lgb_fourth']
    ensemble.models_map = {n: candidate('LightGBM', loss) for n, loss in zip(names, losses)}
    ensemble.models_map['cat'] = candidate('CatBoost', 1.)
    oofs = {n: pd.DataFrame({'prediction': [0., 1.]}) for n in ensemble.models_map}
    filtered = ensemble.filter_candidates(oofs)
    assert list(filtered) == ['lgb_GoldenFeatures', 'lgb_tied', 'cat']
    assert filtered['cat'] is oofs['cat']
    assert ensemble.candidate_filter['families']['LightGBM'] == {
        'included': ['lgb_GoldenFeatures', 'lgb_tied'],
        'excluded': ['lgb_bad', 'lgb_fourth'],
    }
    # At the one-candidate boundary, the earlier equally good model wins.
    ensemble.family_policy = Ensemble.family_policy_for_rows(999)
    assert list(ensemble.filter_candidates(oofs)) == ['lgb_GoldenFeatures', 'cat']


def test_ineligible_models_do_not_consume_family_slots():
    ensemble = Ensemble(optimize_metric='mse', fairness_metric='test',
                        max_single_prediction_time=1.,
                        family_policy=Ensemble.family_policy_for_rows(100))
    ensemble.models_map = {
        'unfair': candidate('LightGBM', 0., fair=False),
        'slow': candidate('LightGBM', 0.),
        'nan': candidate('LightGBM', np.nan),
        'valid': candidate('LightGBM', .5),
    }
    ensemble.model_prediction_time = {'unfair': .1, 'slow': 2., 'nan': .1, 'valid': .1}
    assert list(ensemble.filter_candidates(dict.fromkeys(ensemble.models_map))) == ['valid']
    assert ensemble.candidate_filter['ineligible'] == {
        'unfair': 'fairness', 'slow': 'prediction_time', 'nan': 'nonfinite_validation_loss',
    }


@pytest.mark.parametrize('policy', [None, Ensemble.family_policy_for_rows(20001)])
def test_unrestricted_pool(policy):
    ensemble = Ensemble(family_policy=policy)
    ensemble.models_map = {str(i): candidate('LightGBM', float(i)) for i in range(40)}
    oofs = dict.fromkeys(ensemble.models_map)
    assert list(ensemble.filter_candidates(oofs)) == list(oofs)


def test_json_roundtrip_preserves_policy_and_audit():
    ensemble = Ensemble(family_policy=Ensemble.family_policy_for_rows(20000))
    ensemble.models_map = {str(i): candidate('LightGBM', float(i)) for i in range(6)}
    ensemble.filter_candidates(dict.fromkeys(ensemble.models_map))
    restored = Ensemble()
    restored.from_json(ensemble.to_json())
    assert restored.family_policy == ensemble.family_policy
    assert restored.candidate_filter == ensemble.candidate_filter
    legacy = ensemble.to_json()
    del legacy['family_policy'], legacy['candidate_filter']
    restored.from_json(legacy)
    assert restored.family_policy is None
    assert restored.candidate_filter is None
