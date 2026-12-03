"""Audit a saved grouped or time recipe without fitting or modifying models."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error


def audit(run):
    data = pd.read_csv(run / 'synthetic_data.csv')
    splits = json.loads((run / 'splits.json').read_text())
    metrics = json.loads((run / 'metrics.json').read_text())
    train, test = (np.array(splits[k]) for k in ('outer_train', 'outer_test'))
    assert len(set(train)) == len(train) and len(set(test)) == len(test)
    assert set(train).isdisjoint(test)
    assert min(train.min(), test.min()) >= 0
    assert max(train.max(), test.max()) < len(data)
    assert len(train) == metrics['train_rows'] and len(test) == metrics['test_rows']
    grouped = 'groups' in splits
    if grouped:
        np.testing.assert_array_equal(splits['groups'], data.machine_id)
        assert set(data.machine_id.iloc[train]).isdisjoint(data.machine_id.iloc[test])
        assert set(train) | set(test) == set(range(len(data)))
    else:
        assert splits['dates'] == data.date.tolist()
        assert data.date.is_monotonic_increasing
        assert train.max() + splits['gap_rows'] < test.min()
        assert data.date.iloc[train].max() < data.date.iloc[test].min()
    folds = splits['cv_indices_relative_to_train']
    assert len(folds) == metrics['folds'] == 3
    for i, fold in enumerate(folds):
        a, b = np.array(fold['train']), np.array(fold['validation'])
        assert len(a) and len(b) and set(a).isdisjoint(b)
        assert min(a.min(), b.min()) >= 0 and max(a.max(), b.max()) < len(train)
        for name, indices in (('train', a), ('validation', b)):
            saved = np.load(run / 'automl/folds' / f'fold_{i}_{name}_indices.npy')
            np.testing.assert_array_equal(saved, indices)
        if grouped:
            assert set(data.machine_id.iloc[train[a]]).isdisjoint(data.machine_id.iloc[train[b]])
        else:
            assert a.max() + splits['gap_rows'] < b.min()
            assert data.date.iloc[train[a]].max() < data.date.iloc[train[b]].min()
    leaderboard = pd.read_csv(run / 'automl/leaderboard.csv')
    for row in leaderboard.itertuples():
        oof = pd.read_csv(run / 'automl' / row.name / 'predictions_validation_folds.csv')
        assert set(oof.validation_fold) == set(range(len(folds)))
        scores = []
        for i, fold in enumerate(folds):
            pred = oof[oof.validation_fold == i].sort_values('validation_row')
            indices = np.sort(fold['validation'])
            np.testing.assert_array_equal(pred.validation_row, indices)
            np.testing.assert_allclose(pred.target, data.response.iloc[train[indices]], atol=1e-10)
            scores.append(mean_absolute_error(pred.target, pred.prediction))
        np.testing.assert_allclose(np.mean(scores), row.metric_value, atol=1e-10)
    predictions = pd.read_csv(run / 'test_predictions.csv')
    np.testing.assert_allclose(predictions.actual, data.response.iloc[test], atol=1e-10)
    np.testing.assert_allclose(predictions.baseline, np.median(data.response.iloc[train]))
    for name, column in (('automl_mae', 'predicted'), ('baseline_mae', 'baseline')):
        np.testing.assert_allclose(metrics[name], mean_absolute_error(predictions.actual, predictions[column]))
    np.testing.assert_allclose(predictions.predicted, np.load(run / 'reloaded_predictions.npy'), rtol=1e-7, atol=1e-7)
    assert metrics['package_versions']['mljar-supervised'] == '1.4.0'
    print(f'{run.name}: verified split isolation, saved fold indices, {len(leaderboard)} validation scores, test MAE and saved fresh-process reload predictions.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    audit(parser.parse_args().run.resolve())
