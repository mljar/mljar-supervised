import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from supervised import AutoML
from supervised.nested_features import SharedFeatures, seal, variants, cached
from supervised.preprocessing.goldenfeatures_recurrence import VERSION, discover, unanimous
from supervised.exceptions import AutoMLException


def test_only_unanimous_formulas_and_full_disjoint_partitions():
    rng = np.random.default_rng(42)
    X = pd.DataFrame(rng.normal(size=(120, 3)), columns=['a','b','c'])
    X.loc[:4, 'c'] = np.nan
    y = X.a * X.b
    result = discover(X, y, False, seed=1906, top_k=2)
    assert result['completed'] and len(result['folds']) == 5
    covered = []
    common = None
    for fold in result['folds']:
        tr, va = fold['train_rows'], fold['validation_rows']
        assert not set(tr) & set(va) and set(tr) | set(va) == set(range(120))
        np.testing.assert_allclose(fold['medians']['c'], X.c.iloc[tr].median())
        current = {tuple(r[1:]) for r in fold['shortlist']}
        common = current if common is None else common & current
        covered.extend(va)
    assert sorted(covered) == list(range(120))
    selected = {(f['operation'],f['feature1'],f['feature2']) for f in result['formulas']}
    assert selected == common and ('multiply','a','b') in selected
    assert result == {**discover(X, y, False, seed=1906, top_k=2), 'elapsed_seconds':result['elapsed_seconds']}
    assert not unanimous([[(1.,'sum','a','b')]]*4 + [[(1.,'diff','a','b')]])


def test_no_partial_matches_for_timeout_or_rare_class():
    X = pd.DataFrame({'a':range(20),'b':range(20,40)})
    timeout = discover(X, X.a, False, seconds=0)
    assert timeout['reason'] == 'time_budget' and not timeout['formulas']
    rare = discover(X, [0]*16+[1]*4, True)
    assert rare['reason'] == 'fewer_than_five_rows_per_class' and not rare['formulas']
    one = discover(X[['a']], X.a, False)
    assert not one['formulas'] and not one['completed']


def test_shared_transform_reload_and_cache_identity(tmp_path):
    spec = seal(dict(version=VERSION,fingerprint='input-one', retained=None,
        formulas=[dict(operation='multiply',feature1='a',feature2='b',column='a_multiply_b')]))
    transformer = SharedFeatures(spec)
    transformer.fit_transform(pd.DataFrame({'a':[2.,4.],'b':[3.,5.]}))
    restored = SharedFeatures(**json.loads(json.dumps(transformer.to_json())))
    probe = pd.DataFrame({'a':[np.nan,7.],'b':[10.,2.]})
    pd.testing.assert_frame_equal(transformer.transform(probe),restored.transform(probe))
    assert restored.transform(probe).a_multiply_b.tolist() == [30.,14.]
    path = tmp_path/'golden.json'; path.write_text(json.dumps(spec))
    assert cached(path, 'input-one') == spec
    with pytest.raises(AutoMLException,match='different data'):
        cached(path,'input-two')


def test_tfm_filtered_before_family_shortlist():
    from tests.tests_tuner.test_realmlp import tuner
    t = tuner(algorithms=['Decision Tree','Linear','Random Forest'])
    models = []
    for i, family in enumerate(['Kumo','TabICLv2','Decision Tree','Decision Tree','Linear','Random Forest']):
        params = dict(name=f'{i}_{family}',learner={'model_type':family},preprocessing={},validation_strategy={})
        models.append(SimpleNamespace(params=params,get_type=lambda f=family:f,
            get_name=lambda p=params:p['name'],get_final_loss=lambda n=i:float(n),get_train_time=lambda:1))
    automl = SimpleNamespace(_models=models,_total_time_limit=None,_ml_task='regression')
    spec = seal(dict(version=VERSION,formulas=[dict(operation='sum',feature1='a',feature2='b',column='a_sum_b')],retained=None))
    candidates = variants(automl,t,spec,False)
    assert [p['learner']['model_type'] for p in candidates] == ['Decision Tree','Linear','Random Forest']


@pytest.mark.parametrize('ordinary',[False,True])
def test_compete_default_discovers_once_and_reloads(tmp_path, ordinary):
    rng = np.random.default_rng(12)
    X = pd.DataFrame(rng.normal(size=(100,2)),columns=['a','b'])
    y = X.a*X.b + .01*rng.normal(size=100)
    kwargs = dict(validation_strategy=dict(validation_type='kfold',k_folds=2,shuffle=True,random_seed=1906)) if ordinary else {}
    root = tmp_path/'automl'
    model = AutoML(results_path=str(root),mode='Compete',algorithms=['Decision Tree'],
        total_time_limit=None,start_random_models=1,hill_climbing_steps=0,n_jobs=1,
        train_ensemble=True,explain_level=0,verbose=0,**kwargs)
    model.fit(X,y)
    assert not (root/'errors.md').exists()
    spec = json.loads((root/'golden_features_recurrence/golden.json').read_text())
    assert spec['version'] == VERSION and spec['discovery']['completed']
    assert len(spec['formulas']) == 5
    augmented = [m for m in model._models if 'GoldenFeatures' in m.get_name()]
    assert augmented
    for m in augmented:
        assert m.params['preprocessing']['shared_nested_features'] == spec
        markdown = m.model_markdown()
        assert '## Golden Features' in markdown
        assert '| Feature | Formula | Discovery count |' in markdown
        assert markdown.count('5/5 |') == len(spec['formulas'])
        for formula in spec['formulas']:
            assert formula['column'] in markdown
        assert '../golden_features_recurrence/discovery.json' in markdown
        if not ordinary:
            audit = json.loads((root/m.get_name()/'nested-validation.json').read_text())
            assert audit['feature_selection_scope']=='all_training_five_fold_unanimous'
            assert audit['validation_leakage'] is True
        from supervised.model_framework import ModelFramework
        loaded = ModelFramework.load(str(root),m.get_name())
        pd.testing.assert_frame_equal(m.predict(X.iloc[:10]),loaded.predict(X.iloc[:10]))
    np.testing.assert_allclose(model.predict(X.iloc[:10]),AutoML(results_path=str(root)).predict(X.iloc[:10]))


@pytest.mark.parametrize('budget,stage,eligible,reason', [
    (0, True, True, 'total_time_budget'),
    (100, False, True, 'stage_time_budget'),
    (100, True, False, 'no_eligible_models'),
])
def test_stage_skip_records_specific_reason(tmp_path, monkeypatch, budget, stage, eligible, reason):
    import supervised.nested_features as nested
    from supervised.preprocessing.goldenfeatures_recurrence import prepare_stage
    monkeypatch.setattr(nested, 'remaining_time', lambda a: budget)
    messages = []
    automl = SimpleNamespace(_results_path=str(tmp_path), verbose_print=messages.append,
        _time_ctrl=SimpleNamespace(enough_time_for_step=lambda s: stage),
        _models=[SimpleNamespace(get_type=lambda: 'RealMLP' if eligible else 'Kumo')])
    assert prepare_stage(automl, None) == []
    status = json.loads((tmp_path/'golden_features_recurrence/stage-status.json').read_text())
    assert status['reason'] == reason and status['status'] == 'skipped'
    assert status['message'] in messages[0]
    audit = json.loads((tmp_path/'golden_features_recurrence/discovery.json').read_text())
    assert audit['reason'] == reason and not audit['completed']
    assert not (tmp_path/'golden_features_recurrence/golden.json').exists()


@pytest.mark.parametrize('completed,reason', [(False, 'time_budget'), (True, 'no_unanimous_formulas')])
def test_incomplete_or_empty_discovery_is_explicit(tmp_path, monkeypatch, completed, reason):
    import supervised.preprocessing.goldenfeatures_recurrence as gf
    import supervised.utils.utils as utils
    monkeypatch.setattr(utils, 'load_data', lambda path, **kw: pd.DataFrame({'a':[1.,2.,3.,4.,5.]}))
    monkeypatch.setattr(gf, 'discover', lambda *args, **kw: dict(completed=completed, reason=reason, formulas=[], folds=[]))
    messages = []
    automl = SimpleNamespace(_results_path=str(tmp_path), verbose_print=messages.append,
        _total_time_limit=None, _X_path='X', _y_path='y', _training_store=None, _sample_weight_path=None,
        _ml_task='regression', _random_state=1906, _golden_features=True, _n_jobs=1,
        _time_ctrl=SimpleNamespace(enough_time_for_step=lambda s: True, remaining_step_time=lambda s: 100, log_time=lambda *args: None),
        _models=[SimpleNamespace(get_type=lambda: 'RealMLP')])
    assert gf.prepare_stage(automl, None) == []
    status = json.loads((tmp_path/'golden_features_recurrence/stage-status.json').read_text())
    assert status['reason'] == reason
    assert ('incomplete' if not completed else 'no formulas selected') in messages[0]
    # Reuse the audit without relaunching discovery or changing its checksum.
    monkeypatch.setattr(gf, 'discover', lambda *a, **k: pytest.fail('must reuse discovery'))
    assert gf.prepare_stage(automl, None) == []
