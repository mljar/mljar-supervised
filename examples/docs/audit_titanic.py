"""Audit a completed Titanic example without fitting models.

Usage: python examples/docs/audit_titanic.py RUN_DIRECTORY --data TRAIN_CSV
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, log_loss, precision_score, recall_score, roc_auc_score


def audit(run, data_path):
    summary = json.loads((run / 'summary.json').read_text())
    assert hashlib.sha256(data_path.read_bytes()).hexdigest() == summary['dataset_sha256']
    data = pd.read_csv(data_path)
    split = json.loads((run / 'splits.json').read_text())
    train, test = split['train_source_rows'], split['test_source_rows']
    assert sorted(train + test) == list(range(len(data)))
    groups = data.Ticket.astype(str).str.strip().str.upper()
    assert groups.tolist() == split['ticket_groups']
    assert set(groups.iloc[train]).isdisjoint(groups.iloc[test])
    cv = split['cv_indices_relative_to_train']
    valid_rows = []
    for fold in cv:
        a, b = fold['train'], fold['validation']
        assert sorted(a + b) == list(range(len(train)))
        assert set(groups.iloc[train].iloc[a]).isdisjoint(groups.iloc[train].iloc[b])
        valid_rows.extend(b)
    assert sorted(valid_rows) == list(range(len(train)))
    ldb = pd.read_csv(run / 'automl/leaderboard.csv')
    validation = {}
    for row in ldb.to_dict('records'):
        directory = run / 'automl' / row['name']
        folds = pd.read_csv(directory / 'predictions_validation_folds.csv')
        assert sorted(folds.validation_row.tolist()) == list(range(len(train)))
        np.testing.assert_array_equal(folds.sort_values('validation_row').target, data.Survived.iloc[train])
        scores = []
        for number, frame in folds.groupby('validation_fold'):
            assert sorted(frame.validation_row) == sorted(cv[number]['validation'])
            # Match the published metric's float32 probability conversion.
            scores.append(log_loss(frame.target, frame.prediction.to_numpy(dtype=np.float32), labels=[0, 1]))
        np.testing.assert_allclose(np.mean(scores), row['metric_value'], atol=1e-10)
        validation[row['name']] = {'fold_log_loss': scores, 'mean_log_loss': float(np.mean(scores))}
    predictions = pd.read_csv(run / 'test_predictions.csv')
    assert predictions.source_row.tolist() == test
    np.testing.assert_array_equal(predictions.PassengerId, data.PassengerId.iloc[test])
    np.testing.assert_array_equal(predictions.actual_survived, data.Survived.iloc[test])
    np.testing.assert_allclose(predictions.baseline_probability, data.Survived.iloc[train].mean())
    for name, column in [('automl', 'survival_probability'), ('baseline', 'baseline_probability')]:
        y, p = predictions.actual_survived, predictions[column]
        label = (p >= summary['test_threshold']).astype(int)
        actual = dict(log_loss=log_loss(y, p), auc=roc_auc_score(y, p), accuracy=accuracy_score(y, label),
                      precision=precision_score(y, label, zero_division=0), recall=recall_score(y, label, zero_division=0),
                      confusion_matrix=confusion_matrix(y, label, labels=[0, 1]).tolist())
        for key in actual:
            np.testing.assert_allclose(actual[key], summary['scores'][name][key], atol=1e-10)
    np.testing.assert_allclose(np.load(run / 'reloaded.npy'), predictions.survival_probability, atol=1e-10)
    ensemble = json.loads((run / 'automl/Ensemble/ensemble.json').read_text())
    assert ensemble['validation_score_aggregation'] == 'mean_fold'
    total = sum(member['repeat'] for member in ensemble['selected_models'])
    weights = {m['model']: m['repeat']/total for m in ensemble['selected_models']}
    blended = None
    for name, weight in weights.items():
        frame = pd.read_csv(run / 'automl' / name / 'predictions_validation_folds.csv').set_index(['validation_fold','validation_row']).sort_index()
        term = frame.prediction * weight
        blended = term if blended is None else blended + term
    ensemble_folds = pd.read_csv(run / 'automl/Ensemble/predictions_validation_folds.csv').set_index(['validation_fold','validation_row']).sort_index()
    np.testing.assert_allclose(blended, ensemble_folds.prediction, atol=1e-10)
    result = dict(passed=True, checks=['pinned labeled data', 'disjoint ticket groups in test and all CV folds',
        'source labels and row identities', 'all validation mean-fold scores', 'all held-out metrics',
        'saved ensemble blend matches member weights', 'fresh-process reload probabilities'],
        validation=validation, ensemble_weights=weights,
        sha256={str(p.relative_to(run)): hashlib.sha256(p.read_bytes()).hexdigest()
                for p in (run/'summary.json', run/'splits.json', run/'test_predictions.csv', run/'automl/README.html')})
    (run / 'audit.json').write_text(json.dumps(result, indent=2) + '\n')
    print('Titanic audit passed:', ', '.join(result['checks']))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    parser.add_argument('--data', type=Path, required=True)
    args = parser.parse_args()
    audit(args.run, args.data)
