"""Titanic classification with published MLJAR AutoML 1.4.0.

Install: python -m pip install 'mljar-supervised==1.4.0'
Run: python binary_classifier_Titanic.py --output AutoML_Titanic
The script downloads a pinned labeled training CSV. A held-out portion of that
CSV is used for testing; no externally supplied test labels are used.
"""

import argparse
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import platform
import subprocess
import sys
import time
from urllib.request import urlopen

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.metrics import (
    ConfusionMatrixDisplay, accuracy_score, confusion_matrix, log_loss,
    precision_score, recall_score, roc_auc_score,
)
from sklearn.model_selection import StratifiedGroupKFold
from supervised import AutoML
from threadpoolctl import threadpool_limits

DATA_URL = 'https://raw.githubusercontent.com/pplonski/datasets-for-start/b34b7f862500436ed3e0a7f4ff4feb822867af96/Titanic/train.csv'
DATA_SHA256 = '7d118fef8b6ccf7f81111877bc388536f7b1e498a655e3d649d19aaa010e9f6f'
FEATURES = ['Pclass', 'Sex', 'Age', 'SibSp', 'Parch', 'Fare', 'Embarked']
SEED = 42
THRESHOLD = 0.5  # Fixed before looking at test results.


def load_data(path):
    """Keep the downloaded bytes unchanged and verify the source snapshot."""
    if not path.exists():
        with urlopen(DATA_URL, timeout=60) as response:
            raw = response.read()
        if hashlib.sha256(raw).hexdigest() != DATA_SHA256:
            raise ValueError('The source CSV changed; review it before continuing.')
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(raw)
    if hashlib.sha256(path.read_bytes()).hexdigest() != DATA_SHA256:
        raise ValueError('Dataset checksum mismatch.')
    data = pd.read_csv(path)
    assert data.shape == (891, 12) and data.PassengerId.is_unique
    assert set(data.Survived.unique()) == {0, 1}
    return data


def evaluate(target, probabilities):
    labels = (probabilities >= THRESHOLD).astype(int)
    return {
        'log_loss': float(log_loss(target, probabilities, labels=[0, 1])),
        'auc': float(roc_auc_score(target, probabilities)),
        'accuracy': float(accuracy_score(target, labels)),
        'precision': float(precision_score(target, labels, zero_division=0)),
        'recall': float(recall_score(target, labels, zero_division=0)),
        'confusion_matrix': confusion_matrix(target, labels, labels=[0, 1]).tolist(),
    }


def run(output, data_path, budget, evaluate_only=False):
    # Step 1. Load known labels and choose seven passenger attributes.
    output, data_path = Path(output).resolve(), Path(data_path).resolve()
    if evaluate_only:
        previous = json.loads((output / 'summary.json').read_text())
    else:
        output.mkdir(parents=True, exist_ok=False)
    data = load_data(data_path)
    X, y = data[FEATURES].copy(), data.Survived.copy()
    # Ticket class is a category, not a continuous measurement.
    X['Pclass'] = X['Pclass'].map({1: 'First', 2: 'Second', 3: 'Third'})
    groups = data.Ticket.astype(str).str.strip().str.upper()
    print(f'{len(data)} passengers; {int(y.sum())} survivors; {len(FEATURES)} inputs.', flush=True)

    # Step 2. Reserve one of five grouped splits, then validate within training data.
    train, test = next(StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED).split(X, y, groups))
    X_train, y_train = X.iloc[train].reset_index(drop=True), y.iloc[train].reset_index(drop=True)
    X_test, y_test = X.iloc[test].copy(), y.iloc[test].copy()
    train_groups = groups.iloc[train].reset_index(drop=True)
    cv = list(StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=SEED).split(X_train, y_train, train_groups))
    assert set(groups.iloc[train]).isdisjoint(groups.iloc[test])
    for fit, valid in cv:
        assert set(train_groups.iloc[fit]).isdisjoint(train_groups.iloc[valid])
    splits = {
        'seed': SEED, 'train_source_rows': train.tolist(), 'test_source_rows': test.tolist(),
        'ticket_groups': groups.tolist(),
        'cv_indices_relative_to_train': [{'train': a.tolist(), 'validation': b.tolist()} for a, b in cv],
    }
    if evaluate_only:
        assert splits == json.loads((output / 'splits.json').read_text()), 'Split changed; do not evaluate a different holdout.'
    else:
        (output / 'splits.json').write_text(json.dumps(splits, indent=2) + '\n')
    print(f'Train: {len(train)} rows; held-out test: {len(test)} rows; three ticket-grouped CV folds.', flush=True)

    # Step 3. Train AutoML and a constant-probability reference.
    baseline = DummyClassifier(strategy='prior').fit(X_train, y_train)
    if evaluate_only:
        automl = AutoML(results_path=str(output / 'automl'))
        fit_seconds = previous['fit_wall_seconds']
    else:
        automl = AutoML(
            results_path=str(output / 'automl'),
            mode='Explain',
            algorithms=['Baseline', 'Decision Tree', 'Linear', 'LightGBM'],
            ml_task='binary_classification',
            eval_metric='logloss',
            validation_strategy={'validation_type': 'custom'},
            total_time_limit=budget,
            n_jobs=2,
            explain_level=1,
            random_state=SEED,
        )
        started = time.monotonic()
        with threadpool_limits(limits=2):
            automl.fit(X_train.copy(), y_train.copy(), cv=cv)
        fit_seconds = time.monotonic() - started

    # Step 4. Evaluate once on untouched passengers, at a fixed threshold.
    probabilities = automl.predict_proba(X_test.copy())[:, 1]
    baseline_probabilities = baseline.predict_proba(X_test)[:, 1]
    scores = {'baseline': evaluate(y_test, baseline_probabilities), 'automl': evaluate(y_test, probabilities)}
    print(pd.DataFrame(scores).drop(index='confusion_matrix').to_string(), flush=True)
    pd.DataFrame({
        'source_row': test, 'PassengerId': data.PassengerId.iloc[test].to_numpy(),
        'actual_survived': y_test.to_numpy(), 'survival_probability': probabilities,
        'predicted_survived': (probabilities >= THRESHOLD).astype(int),
        'baseline_probability': baseline_probabilities,
    }).to_csv(output / 'test_predictions.csv', index=False)
    fig, axes = plt.subplots(1, 2, figsize=(9, 4), layout='constrained')
    for ax, (name, result) in zip(axes, scores.items()):
        ConfusionMatrixDisplay(np.array(result['confusion_matrix']),
            display_labels=['Did not survive', 'Survived']).plot(ax=ax, colorbar=False, cmap='Blues')
        ax.set_title(f'{name.title()} · threshold {THRESHOLD}')
    fig.savefig(output / 'confusion-matrix.png', dpi=160)
    plt.close(fig)

    # Step 5. Verify predictions after loading in a separate Python process.
    X_test.to_csv(output / 'test_inputs.csv', index=False)
    X_test.head(3).to_csv(output / 'new_passengers.csv', index=False)
    reload_code = """import numpy as np, pandas as pd, sys
from supervised import AutoML
m = AutoML(results_path=sys.argv[1])
np.save(sys.argv[3], m.predict_proba(pd.read_csv(sys.argv[2]))[:, 1])
"""
    subprocess.run([sys.executable, '-c', reload_code, str(output / 'automl'),
                    str(output / 'test_inputs.csv'), str(output / 'reloaded.npy')], check=True)
    reloaded = np.load(output / 'reloaded.npy')
    np.testing.assert_allclose(probabilities, reloaded, rtol=1e-10, atol=1e-10)
    print('Fresh-process reload matches.', flush=True)

    # Step 6. Open the validation report and record the held-out results separately.
    automl.report()
    params = json.loads((output / 'automl/params.json').read_text())
    leaderboard = pd.read_csv(output / 'automl/leaderboard.csv')
    selected = json.loads(leaderboard.loc[leaderboard.name == params['best_model']].iloc[0].to_json(double_precision=15))
    summary = {
        'dataset': 'Titanic labeled training data', 'dataset_url': DATA_URL, 'dataset_sha256': DATA_SHA256,
        'version': version('mljar-supervised'),
        'commit': '41e3aa70c45c7f927fe68b11311ab72c0d718c62' if version('mljar-supervised') == '1.4.0' else None,
        'python': platform.python_version(), 'platform': platform.platform(),
        'features': FEATURES, 'train_rows': len(train), 'test_rows': len(test),
        'train_survivors': int(y_train.sum()), 'test_survivors': int(y_test.sum()),
        'ticket_groups': int(groups.nunique()), 'seed': SEED, 'test_threshold': THRESHOLD,
        'cpu_threads': 2, 'training_budget_seconds': budget, 'fit_wall_seconds': fit_seconds,
        'validation_strategy': params['validation_strategy'], 'selected_validation_row': selected,
        'scores': scores, 'reload_max_absolute_difference': float(np.max(np.abs(probabilities - reloaded))),
        'packages': {p: version(p) for p in ('mljar-supervised', 'numpy', 'pandas', 'scikit-learn', 'lightgbm')},
    }
    (output / 'summary.json').write_text(json.dumps(summary, indent=2, allow_nan=False) + '\n')
    print(f"Open {output / 'automl/README.html'}", flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=Path('AutoML_Titanic'))
    parser.add_argument('--data', type=Path, default=Path('data/titanic-train.csv'))
    parser.add_argument('--budget', type=int, default=120)
    parser.add_argument('--evaluate-only', action='store_true', help='Re-evaluate a completed run without retraining AutoML.')
    args = parser.parse_args()
    if args.budget <= 0:
        parser.error('--budget must be positive')
    with threadpool_limits(limits=2):
        run(args.output, args.data, args.budget, args.evaluate_only)
