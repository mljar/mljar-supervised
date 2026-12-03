"""Verify a saved fairness tutorial run without fitting models.

Usage: python audit_fairness_example.py RUN_DIRECTORY
Requires the same pandas/numpy/scikit-learn environment as the example.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.datasets import fetch_california_housing
from sklearn.metrics import log_loss, mean_absolute_error


def audit(run):
    summary = json.loads((run / 'summary.json').read_text())
    split = json.loads((run / 'split.json').read_text())
    assert len(set(split['train'])) == summary['train_rows']
    assert len(set(split['test'])) == summary['test_rows']
    assert not set(split['train']) & set(split['test'])
    row = summary['selected_validation_row']
    model = run / 'automl' / row['name']
    framework = json.loads((model / 'framework.json').read_text())
    folds = pd.read_csv(model / 'predictions_validation_folds.csv', float_precision='round_trip')
    oof = pd.read_csv(model / 'predictions_out_of_folds.csv', float_precision='round_trip')
    assert framework['validation_score_aggregation'] == 'mean_fold'
    assert summary['auto_cv_policy']['fairness_cv'] is True
    assert 'nested_cv' not in summary['validation_strategy']
    assert sorted(folds.validation_fold.unique().tolist()) == list(range(8))
    assert len(folds) == len(oof) == summary['train_rows']
    assert folds.validation_row.nunique() == len(oof)
    ordered = folds.sort_values('validation_row').reset_index(drop=True)
    pd.testing.assert_frame_equal(ordered[oof.columns], oof)
    # Match the saved predictions back to the original source rows, not just
    # potentially reset DataFrame indices in a fitted estimator.
    if summary['dataset'].startswith('Adult'):
        source = pd.read_csv(run.parent / 'data.csv')
        source_target = (source.income.str.rstrip('.') == '>50K').astype(int)
        source_group = source.sex
    elif summary['dataset'].startswith('Drug'):
        source = pd.read_csv(run.parent / 'data.csv')
        names = source.cannabis.map({'CL0': 'never_used', 'CL1': 'not_in_last_year',
            'CL2': 'not_in_last_year', 'CL3': 'used_in_last_year', 'CL4': 'used_in_last_year',
            'CL5': 'used_in_last_year', 'CL6': 'used_in_last_year'})
        source_target = names.map({name: i for i, name in enumerate(sorted(names.unique()))})
        source_group = source.gender.replace({0.48246: 'Female', -0.48246: 'Male'})
    else:
        X, y = fetch_california_housing(return_X_y=True, as_frame=True)
        source_target = y * 100_000
        source_group = pd.Series(np.where(X.Latitude >= 37, 'North', 'South'), index=X.index)
    np.testing.assert_allclose(oof.target, source_target.loc[split['train']], atol=1e-10)
    columns = [c for c in oof if c.startswith('prediction')]
    sensitive = [c for c in oof if c.startswith('sensitive_')]
    assert len(sensitive) == 1
    group_column = sensitive[0]
    group_name = group_column.removeprefix('sensitive_')
    assert oof[group_column].tolist() == source_group.loc[split['train']].tolist()
    metric = row['metric_type']
    score = mean_absolute_error if metric == 'mae' else log_loss
    def prediction(frame):
        if len(columns) > 1:
            return frame[columns].to_numpy()
        return frame[columns[0]].to_numpy()
    means = [float(score(f.target, prediction(f))) for _, f in folds.groupby('validation_fold')]
    np.testing.assert_allclose(np.mean(means), row['metric_value'], rtol=1e-8, atol=1e-8)
    if metric == 'mae':
        labels = None
        predicted = prediction(oof)
    elif len(columns) == 1:
        labels = [1]
        predicted = (prediction(oof) > summary['prediction_threshold']).astype(int)
    else:
        labels = [c.removeprefix('prediction_') for c in columns]
        predicted = np.asarray(labels)[np.argmax(prediction(oof), axis=1)]
    groups = []
    for value, frame in oof.groupby(group_column):
        part = predicted[frame.index]
        entry = {'group': str(value), 'rows': len(frame)}
        if metric == 'mae':
            entry['mae'] = float(mean_absolute_error(frame.target, part))
        else:
            for label in labels:
                entry[str(label)] = float(np.round(np.mean(part == label), 4))
        groups.append(entry)
    ratios = {}
    for label in ['mae'] if metric == 'mae' else labels:
        values = [g[str(label)] for g in groups]
        value = round(min(values) / max(values), 4) if max(values) > 0 else None
        key = f'fairness_{group_name}' + (f'__{label}' if labels is not None and len(columns) > 1 else '')
        assert value == row[key], (key, value, row[key])
        ratios[str(label)] = value
    test = pd.read_csv(run / 'test_predictions.csv', float_precision='round_trip')
    assert test.source_row.tolist() == split['test']
    expected_test = names.loc[split['test']] if summary['dataset'].startswith('Drug') else source_target.loc[split['test']]
    np.testing.assert_array_equal(test.target, expected_test)
    assert test.sensitive_group.tolist() == source_group.loc[split['test']].tolist()
    heldout_groups = []
    for group, frame in test.groupby('sensitive_group'):
        entry = {'group': str(group), 'rows': len(frame)}
        if metric == 'mae':
            entry['mae'] = float(mean_absolute_error(frame.target, frame.prediction))
        else:
            for label in labels:
                entry[f'selection_rate_{label}'] = float(np.round(np.mean(frame.prediction == label), 4))
        heldout_groups.append(entry)
    for observed, saved in zip(heldout_groups, summary['held_out']['groups']):
        assert observed['group'] == saved['group']
        for key in observed:
            if key != 'group':
                np.testing.assert_allclose(observed[key], saved[key], atol=1e-12)
    assert summary['reload_max_absolute_difference'] <= 1e-10
    result = {
        'passed': True, 'checks': ['disjoint train/test source rows', 'source targets and groups match saved OOF rows', '8 ordinary CV folds',
        'one out-of-fold prediction per training row', 'mean-fold validation task score',
        'pooled validation fairness ratios', 'held-out group counts and metrics',
        'fresh-process reload comparison recorded by example'],
        'validation_groups': groups, 'validation_ratios': ratios,
        'validation_fold_scores': means,
        'file_sha256': {str(p.relative_to(run)): hashlib.sha256(p.read_bytes()).hexdigest()
                       for p in (run / 'summary.json', run / 'split.json', run / 'test_predictions.csv',
                                 model / 'framework.json', model / 'predictions_validation_folds.csv',
                                 model / 'predictions_out_of_folds.csv')},
    }
    (run / 'audit.json').write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    audit(parser.parse_args().run)
