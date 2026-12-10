import json
import numpy as np
import pandas as pd
import pytest
from sklearn.datasets import make_regression
from supervised import AutoML
from supervised.ensemble import Ensemble

@pytest.mark.parametrize('mode',['Explain','Perform','Compete','Optuna'])
def test_feature_stage_defaults(mode):
    a=AutoML(mode=mode)
    assert a._get_golden_features() is (mode == 'Compete')
    assert a._get_features_selection() is False
    assert a._get_feature_discovery() is False
    assert Ensemble().min_new_model_improvement == .01
    assert Ensemble().validation_score_aggregation == 'mean_fold'

def test_compete_explicit_opt_out_omits_feature_stages_and_reloads(tmp_path):
    X,y=make_regression(n_samples=160,n_features=4,n_informative=2,noise=1,random_state=12)
    X=pd.DataFrame(X,columns=['a','b','c','d']);root=tmp_path/'run'
    a=AutoML(results_path=str(root),mode='Compete',algorithms=['Decision Tree'],
        total_time_limit=180,start_random_models=1,hill_climbing_steps=0,n_jobs=2,
        explain_level=0,verbose=0,golden_features=False)
    a.fit(X,y)
    assert not (root/'shared_nested_features').exists()
    assert not (root/'errors.md').exists()
    progress=json.loads((root/'progress.json').read_text())
    assert not {'golden_features','insert_random_feature','features_selection'}.intersection(progress['all_params'])
    for model in a._models:
        assert not any(x in model.get_name() for x in ['GoldenFeatures','SelectedFeatures','RandomFeature'])
        if model.get_type()=='Ensemble':
            assert model.min_new_model_improvement == .01
            assert model.validation_score_aggregation == 'mean_fold'
            continue
        assert not model.params['preprocessing'].get('shared_nested_features')
        audit=json.loads((root/model.get_name()/'nested-validation.json').read_text())
        assert not audit.get('validation_leakage',False)
        assert len(model.get_out_of_folds())==len(X)
    np.testing.assert_allclose(a.predict(X.iloc[:10]),AutoML(results_path=str(root)).predict(X.iloc[:10]))
