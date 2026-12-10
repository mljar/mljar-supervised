import copy
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.datasets import make_regression, make_classification

from supervised import AutoML
from supervised.exceptions import AutoMLException
from supervised.nested_features import SharedFeatures, seal
from supervised.preprocessing.preprocessing import Preprocessing


def spec(retained=None):
    return seal(dict(version='first_inner_v1', formulas=[dict(feature1='age', feature2='bmi',
        operation='multiply', column='age_multiply_bmi')], retained=retained))


def test_generate_before_select_reload_and_fold_local_imputation():
    X = pd.DataFrame({'age': [200., np.nan, 40.], 'bmi': [30., 25., 20.], 'other': [1., 2., 3.]})
    params = dict(shared_nested_features=spec(['age_multiply_bmi']), shared_nested_feature_scale=True,
                  columns_preprocessing={'age': ['scale_normal']}, target_preprocessing=[])
    prep = Preprocessing(copy.deepcopy(params))
    train, _, _ = prep.fit_and_transform(X, pd.Series([1, 2, 3]))
    assert list(train)==['age_multiply_bmi']
    assert prep._shared_nested_features.medians['age'] == 120.
    loaded = Preprocessing(); loaded.from_json(prep.to_json(), '.')
    before=prep.transform(X, None)[0];after=loaded.transform(X, None)[0]
    pd.testing.assert_frame_equal(before,after)
    assert X.age.isna().sum()==1
    unsigned=pd.DataFrame({'age':np.array([200],dtype=np.uint8),'bmi':np.array([30],dtype=np.uint8)})
    assert SharedFeatures(spec()).fit_transform(unsigned)['age_multiply_bmi'].iloc[0]==6000


def test_tampered_manifest_rejected():
    value=spec();value['retained']=['age']
    with pytest.raises(AutoMLException,match='checksum'):SharedFeatures(value)


@pytest.mark.parametrize('golden,selection',[(True,True),(False,True),(True,False),(False,False)])
def test_integrated_stages_controls_outer_predictions_and_reload(tmp_path,golden,selection):
    X,y=make_regression(n_samples=160,n_features=4,n_informative=2,noise=1,random_state=12)
    X=pd.DataFrame(X,columns=['a','b','c','d'])
    root=tmp_path/'run'
    # Exercise feature stages without a wall-clock-dependent parent shortlist.
    # Automatic 8x5 selection is covered by the RC21 validation tests.
    strategy=dict(validation_type='kfold',k_folds=2,repeats=1,shuffle=True,
                  random_seed=1906,nested_cv=dict(version='rc21_nested_v1',
                  outer_folds=2,inner_folds=3,evaluated_inner_folds=3,
                  shared_feature_policy='first_inner_v1'))
    model=AutoML(results_path=str(root),mode='Compete',algorithms=['Decision Tree'],
        total_time_limit=None,validation_strategy=strategy,
        start_random_models=1,hill_climbing_steps=0,n_jobs=2,
        golden_features=golden,features_selection=selection,explain_level=0,verbose=0)
    model.fit(X,y)
    assert not (root/'errors.md').exists()
    folder=root/'shared_nested_features'
    golden_path = root/'golden_features_recurrence/golden.json'
    assert golden_path.exists()==golden
    assert (folder/'selection.json').exists()==selection
    names=[m.get_name() for m in model._models]
    assert any('_GoldenFeatures' in n for n in names)==golden
    assert any('_SelectedFeatures' in n for n in names)==selection
    assert any('_GoldenFeatures' not in n and '_SelectedFeatures' not in n for n in names)
    if selection:
        from supervised.nested_features import selection_parent
        winner = selection_parent(model)
        selected = json.loads((folder/'selection.json').read_text())
        assert selected['source_candidate']['name'] == winner.get_name()
        assert selected['source_candidate']['inner_loss'] == winner.get_final_loss()
        source_spec = winner.params['preprocessing'].get('shared_nested_features')
        assert selected['formulas'] == (source_spec['formulas'] if source_spec else [])
        assert selected['source_candidate']['shared_features_sha256'] == (source_spec['sha256'] if source_spec else None)
    for candidate in model._models:
        if candidate.get_type()=='Ensemble':continue
        audit=json.loads((root/candidate.get_name()/'nested-validation.json').read_text())
        assert len(candidate.get_out_of_folds())==len(X)
        if candidate.params['preprocessing'].get('shared_nested_features'):
            expected=candidate.params['preprocessing']['shared_nested_features']['sha256']
            assert audit['shared_features_sha256']==expected and audit['validation_leakage']
            for prep in candidate.preprocessings:
                assert prep._shared_nested_features.spec['sha256']==expected
            from supervised.model_framework import ModelFramework
            restored = ModelFramework.load(str(root), candidate.get_name())
            pd.testing.assert_frame_equal(candidate.predict(X.iloc[:10]), restored.predict(X.iloc[:10]))
    if golden:
        manifest=json.loads(golden_path.read_text())
        provenance=manifest['provenance']
        assert provenance['selection_scope'] == 'all_training_five_fold_unanimous'
        assert all(f['occurrences'] == 5 for f in manifest['formulas'])
    pred=model.predict_all(X.iloc[:10]);pd.testing.assert_frame_equal(pred,AutoML(results_path=str(root)).predict_all(X.iloc[:10]))


def test_legacy_nested_policy_does_not_enable_shared_stages(tmp_path):
    from supervised.nested_validation import automatic_policy
    assert automatic_policy('Compete',100,'regression')['shared_feature_policy']=='first_inner_v1'


def test_hill_climbing_preserves_feature_definition_and_name():
    from types import SimpleNamespace
    from unittest.mock import patch
    from tests.tests_tuner.test_realmlp import tuner
    t=tuner(algorithms=['Random Forest'])
    params=t._get_model_params('Random Forest',1,'default')
    params['preprocessing']['shared_nested_features']=spec(['age_multiply_bmi'])
    model=SimpleNamespace(params=params,get_name=lambda:'1_RandomForest_GoldenFeatures_SelectedFeatures')
    frame=pd.DataFrame({'model_type':['Random Forest'],'model':[model]})
    proposal=dict(params['learner'],max_depth=7)
    with patch.object(t,'df_models_algorithms',return_value=(frame,['Random Forest'])), patch('supervised.tuner.mljar_tuner.HillClimbing.get',return_value=[proposal]):
        candidates=t.get_hill_climbing_params([model])
    assert candidates and candidates[0]['name'].endswith('_GoldenFeatures_SelectedFeatures')
    assert candidates[0]['preprocessing']['shared_nested_features']==params['preprocessing']['shared_nested_features']


def test_cache_requires_same_split_and_inputs(tmp_path):
    from supervised.nested_features import cached
    value=seal(dict(version='first_inner_v1',fingerprint='original-inputs',formulas=[],retained=['a']))
    p=tmp_path/'manifest.json';p.write_text(json.dumps(value))
    assert cached(p,'original-inputs')==value
    with pytest.raises(AutoMLException,match='different data'):cached(p,'changed-inputs')


@pytest.mark.parametrize('golden_wins', [False, True])
def test_selection_uses_best_inner_candidate_even_with_saved_golden_features(tmp_path, monkeypatch, golden_wins):
    from types import SimpleNamespace
    from supervised import nested_features as nf

    def candidate(name, inner, outer, shared=None, kind='Decision Tree'):
        return SimpleNamespace(get_name=lambda: name, get_type=lambda: kind,
            get_final_loss=lambda: inner, get_selection_loss=lambda: outer,
            params={'preprocessing': {'shared_nested_features': shared} if shared else {}})

    # Negative losses also exercise the maximized-metric convention. Outer
    # scores deliberately prefer the other model and must not select the parent.
    original = candidate('1_Original', -.8 if golden_wins else -.9, -1.)
    golden = candidate('2_GoldenFeatures', -.9 if golden_wins else -.8, 0., spec())
    invalid = candidate('3_Incomplete', None, -2.)
    nonfinite = candidate('4_Invalid', float('nan'), -2.)
    ensemble = candidate('Ensemble', -3., -3., kind='Ensemble')
    automl = SimpleNamespace(_models=[original, golden, invalid, nonfinite, ensemble],
        _results_path=str(tmp_path), _golden_features=True, _total_time_limit=None,
        verbose_print=lambda *args: None,
        _time_ctrl=SimpleNamespace(enough_time_for_step=lambda step: True, log_time=lambda *args: None))
    folder = tmp_path/'shared_nested_features'; folder.mkdir()
    (folder/'golden.json').write_text(json.dumps(spec()))
    captured = []
    monkeypatch.setattr(nf, 'select_features', lambda a, f, p: captured.append(p))
    monkeypatch.setattr(nf, 'discover', lambda *args: pytest.fail('Must use candidate features, not discovery cache'))
    nf.prepare_stage(automl, None, 'insert_random_feature')
    assert captured == [golden if golden_wins else original]
