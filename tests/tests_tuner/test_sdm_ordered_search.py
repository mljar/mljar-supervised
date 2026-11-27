import copy
import json
from unittest.mock import patch

import pytest

from supervised.tuner.sdm_search import configurations, fallback_skip, VERSION, LEGACY_VERSIONS, SUPPORTED_VERSIONS
from supervised.tuner.algorithm_early_stopping import AlgorithmEarlyStopping
from tests.tests_tuner.test_sdm import tuner


@pytest.mark.parametrize('algorithm,expected', [
    ('Kumo', [('large', 16), ('medium', 8), ('small', 8)]),
    ('TabICLv2', [(None, 8)]),
])
def test_order_seed_and_no_random_draws(algorithm, expected):
    t = tuner(algorithms=[algorithm])
    with patch('supervised.tuner.mljar_tuner.RandomParameters.get', side_effect=AssertionError('random draw')):
        defaults = t.default_params(0)
        defaults[0]['status'] = 'trained'
        t._unique_params_keys.append(t.get_params_key(defaults[0]))
        candidates = defaults + t.get_not_so_random_params(1, [])
    assert [(p['learner'].get('size'), p['learner']['num_estimators']) for p in candidates] == expected
    assert {p['learner']['seed'] for p in candidates} == {42}
    assert {p['learner']['precision'] for p in candidates} == {'fp16'}
    assert len({t.get_params_key(p) for p in candidates}) == len(candidates)
    assert all(p['sdm_search'] == VERSION for p in candidates)


def queue():
    t = tuner()
    return {'default_algorithms': t.default_params(0), 'not_so_random': t.get_not_so_random_params(1, [])}


@pytest.mark.parametrize('outcome', ['trained', 'error', 'skipped', 'initialized'])
def test_each_size_is_independent_of_larger_outcome(outcome):
    state = queue()
    state['default_algorithms'][0]['status'] = outcome
    for p in state['not_so_random']:
        assert fallback_skip(p, state) is None


def test_size_search_resume_preserves_identities_and_skips_completed_candidates():
    state = queue()
    state['default_algorithms'][0]['status'] = 'trained'
    medium, small = state['not_so_random']
    medium.update(status='skipped', resource_skip={'reason': 'cuda_oom'})
    restored = json.loads(json.dumps(state))
    pending = [p for group in restored.values() for p in group
               if p['status'] not in ('trained', 'skipped')]
    assert pending == [small]
    assert fallback_skip(pending[0], restored) is None
    t = tuner()
    t._unique_params_keys = [t.get_params_key(p) for group in restored.values() for p in group]
    assert t.default_params(3) == []
    assert t.get_not_so_random_params(3, []) == []


@pytest.mark.parametrize('size,count', [('large', 16), ('medium', 8), ('small', 8)])
def test_fixed_size_uses_its_checkpoint_default(size, count):
    t = tuner(custom_params={'kumo': {'size': size}})
    p = t.default_params(0)[0]
    assert (p['learner']['size'], p['learner']['num_estimators']) == (size, count)
    assert t.get_not_so_random_params(1, []) == []


def test_fixed_overrides_do_not_escape_or_repeat_default():
    t = tuner(custom_params={'kumo': {'size': 'medium', 'num_estimators': 16, 'precision': 'fp32'}})
    d=t.default_params(0)[0]
    assert (d['learner']['size'],d['learner']['num_estimators'],d['learner']['precision']) == ('medium',16,'fp32')
    assert t.get_not_so_random_params(1, []) == []


def test_new_kumo_search_rejects_override_above_cap():
    with pytest.raises(ValueError, match='must not exceed 16'):
        tuner(custom_params={'kumo': {'num_estimators': 32}})
    with pytest.raises(ValueError, match='must not exceed 16'):
        configurations('Kumo', {'num_estimators': 32})
    # The adapter still accepts historical models for loading/inference.
    from supervised.algorithms.sdm import validate_options
    validate_options({'num_estimators': 32}, 'Kumo')


@pytest.mark.parametrize("version", SUPPORTED_VERSIONS)
def test_ordered_sweep_ignores_score_based_early_stopping(version):
    policy=AlgorithmEarlyStopping('auc')
    p=queue()['default_algorithms'][0]
    p['sdm_search'] = version
    # This must short-circuit even when no validation state has been initialized.
    policy.validation_key=lambda _: (_ for _ in ()).throw(AssertionError('score gate'))
    assert policy.decision('not_so_random',p) is None
    assert not policy.skip_candidate('not_so_random',p)


def test_automl_persists_resource_rejections_and_exhausts_ordered_queue(tmp_path, monkeypatch):
    import pandas as pd
    from supervised import AutoML
    from supervised.exceptions import AutoMLException, ResourceAdmissionError

    model = AutoML(mode='Compete', algorithms=['Kumo', 'TabICLv2'],
                   results_path=str(tmp_path/'run'), total_time_limit=300,
                   validation_strategy={'validation_type':'kfold','k_folds':2},
                   golden_features=False, features_selection=False,
                   stack_models=False, train_ensemble=False, n_jobs=1, verbose=0)
    calls=[]
    def reject(params):
        calls.append(dict(params['learner']))
        raise ResourceAdmissionError('simulated memory admission', {'reason':'cuda_oom'})
    monkeypatch.setattr(model, 'train_model', reject)
    monkeypatch.setattr('supervised.algorithms.sdm.check_dependencies', lambda: None)
    with pytest.raises(AutoMLException, match='No models produced'):
        model.fit(pd.DataFrame({'x':range(40),'z':[0,1]*20}), pd.Series([0,1]*20))
    state=json.loads((tmp_path/'run/progress.json').read_text())
    assert [(p['size'],p['num_estimators']) for p in calls if p['model_type']=='Kumo'] == [
        ('large',16), ('medium',8), ('small',8)]
    assert [p['num_estimators'] for p in calls if p['model_type']=='TabICLv2'] == [8]
    records=[p for group in state['all_params'].values() for p in group]
    assert len([p for p in records if p.get('resource_skip')])==4
    assert all(p.get('status')=='skipped' for p in records)


@pytest.mark.parametrize('version', LEGACY_VERSIONS)
def test_saved_size_fallback_still_respects_larger_trained_model(version):
    state = queue()
    for group in state.values():
        for params in group:
            params['sdm_search'] = version
    state['default_algorithms'][0]['status'] = 'trained'
    medium = next(p for p in state['not_so_random'] if p['learner']['size'] == 'medium')
    assert fallback_skip(medium, state) == 'larger_size_fits'


@pytest.mark.parametrize('version', LEGACY_VERSIONS)
@pytest.mark.parametrize('resource_rejection', [False, True])
def test_legacy_fallback_requires_resource_rejection(version, resource_rejection):
    state = queue()
    for group in state.values():
        for p in group:
            p['sdm_search'] = version
    large = state['default_algorithms'][0]
    large['status'] = 'skipped'
    if resource_rejection:
        large['resource_skip'] = {'reason': 'cuda_oom'}
    medium = state['not_so_random'][0]
    assert fallback_skip(medium, state) == (
        None if resource_rejection else 'larger_size_not_ruled_out_by_resources')
