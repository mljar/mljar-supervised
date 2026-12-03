"""Random-data experiment with published MLJAR AutoML 1.4.0.

Install: python -m pip install 'mljar-supervised==1.4.0'
Run: python binary_classifier_random.py --output AutoML_Random
Use --evaluate-only with a completed output directory to avoid retraining.
"""

import argparse
from importlib.metadata import version
import json
from pathlib import Path
import platform
import subprocess
import sys
import time

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import log_loss, roc_auc_score
from supervised import AutoML
from threadpoolctl import threadpool_limits

DEVELOPMENT_SEED = 42
TEST_SEED = 43
FEATURES = [f'f{i}' for i in range(10)]


def random_data(rows, seed):
    rng = np.random.default_rng(seed)
    X = pd.DataFrame(rng.uniform(size=(rows, len(FEATURES))), columns=FEATURES)
    # Labels do not depend on any feature.
    y = pd.Series(rng.integers(0, 2, size=rows), name='target')
    return X, y


def scores(y, probability):
    return {'auc': float(roc_auc_score(y, probability)),
            'log_loss': float(log_loss(y, probability, labels=[0, 1]))}


def run(output, evaluate_only=False):
    output = Path(output).resolve()
    if not evaluate_only:
        output.mkdir(parents=True, exist_ok=False)
    X, y = random_data(1000, DEVELOPMENT_SEED)
    if evaluate_only:
        automl = AutoML(results_path=str(output / 'automl'))
    else:
        pd.concat([X, y], axis=1).to_csv(output / 'development.csv', index=False)
        automl = AutoML(
            results_path=str(output / 'automl'),
            mode='Explain',
            algorithms=['Baseline', 'Decision Tree', 'Linear', 'LightGBM'],
            ml_task='binary_classification',
            eval_metric='auc',
            validation_strategy={'validation_type': 'split', 'train_ratio': 0.75,
                                 'shuffle': True, 'stratify': True, 'random_seed': 42},
            total_time_limit=120,
            n_jobs=2,
            explain_level=1,
            golden_features=False,
            features_selection=False,
            random_state=42,
        )
        started = time.monotonic()
        with threadpool_limits(limits=2):
            automl.fit(X.copy(), y.copy())
        (output / 'fit-timing.json').write_text(json.dumps({
            'fit_wall_seconds': time.monotonic() - started}) + '\n')

    # Model selection is complete before generating or evaluating test data.
    params = json.loads((output / 'automl/params.json').read_text())
    selected_name = params['best_model']
    leaderboard = pd.read_csv(output / 'automl/leaderboard.csv')
    selected = leaderboard.loc[leaderboard.name == selected_name].iloc[0]
    fit_rows = np.load(output / 'automl/split_train_indices.npy')
    validation_rows = np.load(output / 'automl/split_validation_indices.npy')
    assert len(fit_rows) == 750 and len(validation_rows) == 250
    assert set(fit_rows).isdisjoint(validation_rows)
    assert set(fit_rows) | set(validation_rows) == set(range(1000))
    pd.testing.assert_frame_equal(pd.read_csv(output / 'development.csv'), pd.concat([X, y], axis=1))
    X_test, y_test = random_data(5000, TEST_SEED)
    probability = automl.predict_proba(X_test.copy())[:, 1]
    # Use the same 750 fitting rows as AutoML's Baseline candidate.
    baseline_probability = np.full(len(y_test), float(y.iloc[fit_rows].mean()))
    test_scores = {'baseline': scores(y_test, baseline_probability),
                   'selected': scores(y_test, probability)}
    pd.DataFrame({'row': np.arange(len(y_test)), 'target': y_test.to_numpy(),
                  'selected_probability': probability,
                  'baseline_probability': baseline_probability}).to_csv(output / 'test_predictions.csv', index=False)
    X_test.to_csv(output / 'test_inputs.csv', index=False)

    reload_code = """import numpy as np, pandas as pd, sys
from supervised import AutoML
m = AutoML(results_path=sys.argv[1])
np.save(sys.argv[3], m.predict_proba(pd.read_csv(sys.argv[2]))[:, 1])
"""
    subprocess.run([sys.executable, '-c', reload_code, str(output / 'automl'),
                    str(output / 'test_inputs.csv'), str(output / 'reloaded.npy')], check=True, cwd=output)
    reloaded = np.load(output / 'reloaded.npy')
    np.testing.assert_allclose(probability, reloaded, atol=1e-10, rtol=1e-10)
    automl.report()

    # These are observed measurements; the test set does not rank candidates.
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), layout='constrained')
    colors = ['#008eb5' if n == selected_name else '#b8c5cc' for n in leaderboard.name]
    axes[0].barh(leaderboard.name, leaderboard.metric_value, color=colors)
    axes[0].invert_yaxis()
    axes[0].set_title('Validation: 250 rows\nUsed to select the model')
    axes[1].barh(['Baseline', selected_name],
                 [test_scores['baseline']['auc'], test_scores['selected']['auc']],
                 color=['#b8c5cc', '#008eb5'])
    axes[1].invert_yaxis()
    axes[1].set_title('Independent test: 5,000 rows\nEvaluated after selection')
    for ax in axes:
        ax.axvline(0.5, color='#333333', linestyle='--', linewidth=1)
        ax.set_xlim(0, 1)
        ax.set_xlabel('AUC (higher is better; chance = 0.5)')
    fig.savefig(output / 'validation-vs-test.png', dpi=160)
    plt.close(fig)
    summary = {
        'version': version('mljar-supervised'), 'python': platform.python_version(),
        'platform': platform.platform(), 'development_seed': DEVELOPMENT_SEED,
        'test_seed': TEST_SEED, 'development_rows': len(X), 'fitting_rows': len(fit_rows),
        'validation_rows': len(validation_rows), 'test_rows': len(X_test),
        'features': FEATURES, 'cpu_threads': 2, 'training_budget_seconds': 120,
        **json.loads((output / 'fit-timing.json').read_text()),
        'selected_model': selected_name, 'selected_validation_auc': float(selected.metric_value),
        'test_scores': test_scores,
        'reload_max_absolute_difference': float(np.max(np.abs(probability - reloaded))),
        'packages': {p: version(p) for p in ('mljar-supervised', 'numpy', 'pandas', 'scikit-learn', 'lightgbm')},
    }
    (output / 'summary.json').write_text(json.dumps(summary, indent=2, allow_nan=False) + '\n')
    print('Validation leaderboard:\n' + leaderboard[['name', 'metric_value']].to_string(index=False), flush=True)
    print('Independent test scores:\n' + pd.DataFrame(test_scores).to_string(), flush=True)
    print('Fresh-process reload matches. Open ' + str(output / 'automl/README.html'), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=Path('AutoML_Random'))
    parser.add_argument('--evaluate-only', action='store_true', help='Evaluate saved models; never call fit().')
    args = parser.parse_args()
    with threadpool_limits(limits=2):
        run(args.output, args.evaluate_only)
