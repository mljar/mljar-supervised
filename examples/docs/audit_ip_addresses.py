"""Audit the saved IP tutorial pipeline; never train another model.

Uses preprocessing internals for documentation verification only. Users should
pass raw strings to AutoML.predict() rather than depend on these internals.
"""
import argparse
import hashlib
from importlib.metadata import version
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
import supervised
from supervised import AutoML
from supervised.preprocessing.ip_transformer import IPTransformer
from supervised.preprocessing.preprocessing import Preprocessing
from supervised.preprocessing.preprocessing_utils import PreprocessingUtils


def audit(run):
    assert version('mljar-supervised') == '1.4.0'
    assert '/site-packages/' in supervised.__file__, 'Audit the installed release, outside the checkout import path.'
    def model_hashes():
        return {str(p.relative_to(run)): hashlib.sha256(p.read_bytes()).hexdigest()
                for p in run.rglob('*') if p.is_file() and
                (p.name.startswith('learner') or p.name in ('framework.json', 'params.json'))}
    before = model_hashes()
    params = json.loads((run / 'params.json').read_text())
    framework = json.loads((run / params['best_model'] / 'framework.json').read_text())
    pipeline = Preprocessing()
    pipeline.from_json(framework['preprocessing'][0], str(run))
    raw = pd.read_csv(run / 'example/prediction-input.csv')
    transformed, _, _ = pipeline.transform(raw.copy(), None)
    expected = pd.DataFrame({
        'request_count': [12, 7, 3], 'client_ip_IP_Version': [4, 6, 0],
        'client_ip_IP_IPv4_1': [192, 0, 0], 'client_ip_IP_IPv4_3': [2, 0, 0],
        'client_ip_IP_IPv4_4': [200, 0, 0], 'client_ip_IP_IPv6_1': [0, 8193, 0],
        'client_ip_IP_IPv6_2': [0, 3512, 0], 'client_ip_IP_IPv6_8': [0, 200, 0],
        'client_ip_IP_Missing': [0, 0, 1],
    })
    pd.testing.assert_frame_equal(transformed, expected, check_dtype=False)
    X = pd.DataFrame({'client_ip': [f'192.0.2.{i}' if i % 2 == 0 else f'2001:db8::{i:x}' for i in range(1, 129)],
                      'request_count': [(i*7) % 50 + 1 for i in range(1, 129)]})
    X.loc[[9, 89], 'client_ip'] = None
    y = pd.Series([int(i > 64) for i in range(1, 129)])
    train, valid = train_test_split(np.arange(128), train_size=.75, test_size=.25,
                                    shuffle=True, stratify=y, random_state=1234)
    np.testing.assert_array_equal(np.load(run / 'split_train_indices.npy'), train)
    np.testing.assert_array_equal(np.load(run / 'split_validation_indices.npy'), valid)
    fitted_transform = IPTransformer()
    fitted_transform.fit(X.iloc[train].copy(), 'client_ip')
    state = framework['preprocessing'][0]['ip_transforms'][0]
    assert fitted_transform.to_json() == state
    training_values, _, _ = pipeline.transform(X.iloc[train].copy(), None)
    assert training_values.nunique().gt(1).all()
    # Batch composition cannot alter the saved schema.
    for i in range(len(raw)):
        one, _, _ = pipeline.transform(raw.iloc[[i]].copy(), None)
        pd.testing.assert_frame_equal(one, transformed.iloc[[i]])
    equivalent = raw.copy()
    equivalent.loc[0, 'client_ip'] = ' 192.0.2.200 '
    equivalent.loc[1, 'client_ip'] = '2001:0db8:0000:0000:0000:0000:0000:00c8'
    expanded, _, _ = pipeline.transform(equivalent.copy(), None)
    pd.testing.assert_frame_equal(expanded, transformed)
    model = AutoML(results_path=str(run))
    saved = pd.read_csv(run / 'example/predictions.csv')
    reloaded = pd.read_csv(run / 'example/reloaded.csv')
    np.testing.assert_array_equal(model.predict(raw.copy()), saved.prediction)
    np.testing.assert_allclose(model.predict_proba(raw.copy())[:, 1], saved.probability_1, atol=1e-12)
    np.testing.assert_array_equal(saved.prediction, reloaded.prediction)
    np.testing.assert_allclose(saved.probability_1, reloaded.probability_1, atol=1e-12)
    np.testing.assert_allclose(model.predict_proba(equivalent.copy())[:, 1], saved.probability_1, atol=1e-12)
    errors = {}
    for value in ['invalid', '192.0.2.0/24', '192.0.2.1:80', 'fe80::1%eth0']:
        try:
            model.predict(pd.DataFrame({'client_ip': [value], 'request_count': [1]}))
        except ValueError as exc:
            assert 'client_ip' in str(exc) and 'row' in str(exc)
            errors[value] = str(exc)
        else:
            raise AssertionError('Malformed address was accepted: ' + value)
    assert PreprocessingUtils.get_type(pd.Series(['192.0.2.1', '2001:db8::1'], dtype='category')) == PreprocessingUtils.CATEGORICAL
    assert not PreprocessingUtils.is_ip(pd.Series(['192.0.2.1', 'not-an-IP']))
    # Check the documented IPv4-only schema example, with no second model fit.
    ipv4 = IPTransformer()
    ipv4.fit(pd.DataFrame({'client_ip': ['192.0.2.1', '192.0.2.2', '192.0.2.3']}), 'client_ip')
    assert ipv4.to_json()['new_columns'] == ['client_ip_IP_IPv4_4']
    new = ipv4.transform(pd.DataFrame({'client_ip': ['192.0.2.200', '2001:db8::c8', None]}))
    np.testing.assert_array_equal(new.to_numpy(), [[200], [0], [0]])
    assert before == model_hashes(), 'Saved training artifacts changed'
    transformed.to_csv(run / 'example/transformed-input.csv', index=False)
    result = {'passed': True, 'runtime_import': supervised.__file__, 'version': version('mljar-supervised'),
              'fitting_rows': len(train), 'validation_rows': len(valid),
              'model_input_columns': transformed.columns.tolist(), 'ip_schema': state,
              'saved_threshold': framework['threshold'],
              'invalid_prediction_errors': errors, 'training_artifacts_unchanged': len(before),
              'checks': ['Exact values of all nine model inputs', 'Schema fitted on the saved 96-row fitting split',
                         'Constant IP columns omitted', 'Single-row batches retain the schema',
                         'Equivalent IPv6 and surrounding whitespace', 'Labels and probabilities after reload',
                         'Malformed prediction values rejected', 'Categorical opt-out and mixed training values',
                         'IPv4-only schema handles new IPv6/missing inputs without adding columns']}
    (run / 'example/audit.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    audit(parser.parse_args().run.resolve())
