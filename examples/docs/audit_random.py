"""Check a completed random-data example without fitting or modifying models."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.model_selection import train_test_split


def audit(run):
    summary = json.loads((run / 'summary.json').read_text())
    data = pd.read_csv(run / 'development.csv')
    rng = np.random.default_rng(42)
    np.testing.assert_allclose(data.iloc[:, :10], rng.uniform(size=(1000, 10)), atol=1e-14)
    np.testing.assert_array_equal(data.target, rng.integers(0, 2, size=1000))
    train, valid = train_test_split(np.arange(1000), train_size=.75, test_size=.25,
                                    shuffle=True, stratify=data.target, random_state=42)
    np.testing.assert_array_equal(np.load(run / 'automl/split_train_indices.npy'), train)
    np.testing.assert_array_equal(np.load(run / 'automl/split_validation_indices.npy'), valid)
    leaderboard = pd.read_csv(run / 'automl/leaderboard.csv')
    validation = {}
    for row in leaderboard.itertuples():
        frame = pd.read_csv(run / 'automl' / row.name / 'predictions_validation_folds.csv').sort_values('validation_row')
        np.testing.assert_array_equal(frame.validation_row, np.sort(valid))
        np.testing.assert_array_equal(frame.target, data.target.iloc[np.sort(valid)])
        assert set(frame.validation_fold) == {0}
        np.testing.assert_allclose(roc_auc_score(frame.target, frame.prediction), row.metric_value, atol=1e-12)
        validation[row.name] = frame.prediction.to_numpy()
    ensemble = json.loads((run / 'automl/Ensemble/ensemble.json').read_text())
    members = ensemble['selected_models']
    total = sum(m['repeat'] for m in members)
    weights = {m['model']: m['repeat'] / total for m in members}
    np.testing.assert_allclose(validation['Ensemble'], sum(weights[k]*validation[k] for k in weights), atol=1e-12)
    params = json.loads((run / 'automl/params.json').read_text())
    assert summary['selected_model'] == params['best_model'] == leaderboard.loc[leaderboard.metric_value.idxmax(), 'name']
    np.testing.assert_allclose(summary['selected_validation_auc'], leaderboard.metric_value.max())
    rng = np.random.default_rng(43)
    np.testing.assert_allclose(pd.read_csv(run / 'test_inputs.csv'), rng.uniform(size=(5000, 10)), atol=1e-14)
    target = rng.integers(0, 2, size=5000)
    predictions = pd.read_csv(run / 'test_predictions.csv')
    np.testing.assert_array_equal(predictions.row, np.arange(5000))
    np.testing.assert_array_equal(predictions.target, target)
    np.testing.assert_allclose(predictions.baseline_probability, data.target.iloc[train].mean())
    for model in ('baseline', 'selected'):
        probability = predictions[model + '_probability']
        np.testing.assert_allclose(summary['test_scores'][model]['auc'], roc_auc_score(target, probability), atol=1e-12)
        np.testing.assert_allclose(summary['test_scores'][model]['log_loss'], log_loss(target, probability), atol=1e-12)
    np.testing.assert_allclose(predictions.selected_probability, np.load(run / 'reloaded.npy'), atol=1e-10, rtol=1e-10)
    assert summary['version'] == '1.4.0'
    result = {'passed': True, 'validation_scores_checked': len(leaderboard),
              'ensemble_weights': weights, 'test_rows_checked': len(target),
              'checks': ['Seeded development and independent test data', 'Saved 750/250 split',
                         'Every validation AUC', 'Ensemble weighted probabilities',
                         'Validation-selected winner', 'Test AUC and log loss', 'Fresh-process reload']}
    print(json.dumps(result, indent=2))
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    audit(parser.parse_args().run.resolve())
