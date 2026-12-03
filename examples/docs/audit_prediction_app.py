"""Compare a generated app with its original saved model, without training.

Run in the app's dependency environment, outside the checkout import path.
"""
import argparse
import base64
import importlib.util
import io
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
from supervised import AutoML


def audit(app, results, inputs):
    AutoML.fit = lambda *a, **k: (_ for _ in ()).throw(AssertionError('Training forbidden in app audit'))
    spec = importlib.util.spec_from_file_location('audited_app_support', app / 'app_support.py')
    support = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(support)
    manifest = support.manifest()
    model = AutoML(results_path=str(results))
    frame = pd.read_csv(inputs)
    columns = [f['name'] for f in support.feature_schema()]
    frame = frame[columns]
    reference = model.predict_all(frame.copy()).reset_index(drop=True)
    widgets = {f['name']: SimpleNamespace(value=f['default']) for f in support.feature_schema()}
    defaults = support.widgets_to_dataframe(widgets)
    single = support.predict_single(defaults.copy())
    expected_single = model.predict_all(defaults.copy())
    pd.testing.assert_frame_equal(single['table'], expected_single, check_dtype=False, atol=1e-10, rtol=1e-10)
    # Reverse CSV column order and retain a non-model column to check schema ordering.
    uploaded = frame[list(reversed(columns))].copy()
    uploaded['example_row'] = range(len(uploaded))
    scored, error = support.batch_predict(SimpleNamespace(value=uploaded.to_csv(index=False).encode()))
    assert error is None, error
    pd.testing.assert_frame_equal(scored[reference.columns], reference, check_dtype=False, atol=1e-10, rtol=1e-10)
    np.testing.assert_array_equal(scored.example_row, np.arange(len(frame)))
    payload = base64.b64decode(support.csv_download_payload(scored))
    downloaded = pd.read_csv(io.BytesIO(payload))
    pd.testing.assert_frame_equal(downloaded, scored, check_dtype=False, atol=1e-10, rtol=1e-10)
    missing = uploaded.drop(columns=[columns[0]])
    _, message = support.batch_predict(SimpleNamespace(value=missing.to_csv(index=False).encode()))
    assert message == 'Missing required columns: ' + columns[0]
    # All original inputs, including missing values, are audited above. A compact
    # complete-row sample is easier to enter manually in the browser walkthrough.
    sample = frame.dropna().head(5)
    assert len(sample) == 5
    sample.to_csv(app.parent / 'sample-input.csv', index=False)
    reference.to_csv(app.parent / 'reference-predictions.csv', index=False)
    scored.to_csv(app.parent / 'app-predictions.csv', index=False)
    single['table'].to_csv(app.parent / 'default-form-prediction.csv', index=False)
    defaults.to_csv(app.parent / 'default-form-input.csv', index=False)
    evidence = {
        'task': manifest['model_task'], 'input_rows_checked': len(frame),
        'input_features': columns, 'selected_models': manifest['automl_bundle']['selected_models'],
        'default_form_input': json.loads(defaults.to_json(orient='records'))[0],
        'default_form_prediction': json.loads(single['table'].to_json(orient='records'))[0],
        'single_matches': True, 'batch_matches': True, 'download_round_trip_matches': True,
        'missing_column_error_verified': True, 'tolerance': 1e-10, 'training_blocked': True,
    }
    (app.parent / 'audit.json').write_text(json.dumps(evidence, indent=2) + '\n')
    print(json.dumps(evidence, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('app', type=Path)
    parser.add_argument('results', type=Path)
    parser.add_argument('inputs', type=Path)
    args = parser.parse_args()
    audit(args.app.resolve(), args.results.resolve(), args.inputs.resolve())
