"""Sync the measured random-data tutorial and downloads without training."""
import argparse
import hashlib
import json
from pathlib import Path
import textwrap

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / 'examples/scripts/binary_classifier_random.py'
PAGE = ROOT / 'docs/docs/tutorials/random.md'
ASSETS = ROOT / 'docs/docs/assets/random'


def replace(page, name, content):
    start, end = f'<!-- random-{name}:start -->', f'<!-- random-{name}:end -->'
    before, rest = page.split(start, 1)
    _, after = rest.split(end, 1)
    return before + start + '\n' + content.strip() + '\n' + end + after


def main(check):
    source = SCRIPT.read_text()
    evidence = json.loads((ASSETS / 'evidence.json').read_text())
    assert hashlib.sha256(source.encode()).hexdigest() == evidence['source_script_sha256'], 'Refresh measurement evidence after changing the example.'
    for name, digest in evidence['asset_sha256'].items():
        assert hashlib.sha256((ASSETS / name).read_bytes()).hexdigest() == digest, name
    assert evidence['audit']['passed'] and evidence['summary']['version'] == '1.4.0'
    summary = evidence['summary']
    page = PAGE.read_text()
    code = source[source.index('        automl = AutoML(\n'):source.index('        started = time.monotonic()')]
    code = 'X, y = random_data(1000, DEVELOPMENT_SEED)\n\n' + textwrap.dedent(code).strip() + '\nautoml.fit(X.copy(), y.copy())'
    # The complete download supplies imports, random_data(), and output.
    page = replace(page, 'code', 'The main training step below comes from the full script:\n\n```python\n' + code + '\n```')
    results = f"Recorded on **{evidence['recorded_on']}**, with published **MLJAR AutoML 1.4.0**, Python **{summary['python']}**, and two CPU threads on Linux.\n\n"
    results += '| Model | Validation AUC ↑ |\n| --- | ---: |\n'
    for row in evidence['validation_leaderboard']:
        name = row['name'] + (' **(selected)**' if row['name'] == summary['selected_model'] else '')
        results += f"| {name} | {row['metric_value']:.5f} |\n"
    results += '\nThe independent test set is evaluated only after selection:\n\n| Model | Test AUC ↑ | Test log loss ↓ |\n| --- | ---: | ---: |\n'
    for key, name in [('baseline', 'Constant baseline'), ('selected', 'Selected ' + summary['selected_model'])]:
        s = summary['test_scores'][key]
        results += f"| {name} | {s['auc']:.5f} | {s['log_loss']:.5f} |\n"
    results += '\nEnsemble weights: ' + ', '.join(f'**{value:.2%} `{name}`**' for name, value in evidence['audit']['ensemble_weights'].items()) + '.\n\n'
    results += f"Time inside `fit()`: **{summary['fit_wall_seconds']:.1f} seconds** on an Intel Core i9-10980XE server, using two CPU threads. "
    results += 'This excludes interpreter startup, test evaluation and reload; timings and scores can vary with dependencies and time-limited training. '
    results += 'Training completed once. An evaluation path correction was recovered using the saved models, without retraining.\n\n'
    results += 'The saved splits, every validation AUC, ensemble blend, test metrics and fresh-process reload passed the audit. '
    results += '[Measurement record](../assets/random/evidence.json) · [Training output](../assets/random/run-output.txt) · [Evaluation output](../assets/random/evaluation-output.txt).'
    page = replace(page, 'results', results)
    cells = []
    def add(kind, content):
        cell = {'cell_type': kind, 'id': f'random-{len(cells):02d}', 'metadata': {}, 'source': content.strip() + '\n'}
        if kind == 'code':
            compile(content, cell['id'], 'exec')
            cell.update(execution_count=None, outputs=[])
        cells.append(cell)
    add('markdown', '''# AutoML on random data

This self-contained example follows the [random-data tutorial](https://supervised.mljar.com/tutorials/random/).
Install `mljar-supervised==1.4.0` and `jupyterlab` into your environment before launching the notebook.
It uses two CPU threads, no GPU, and a 120-second training budget.

The data have ten uniform random features and independently random binary labels.
The 1,000 development rows (seed 42) are split into 750 fitting and 250 validation rows.
AutoML chooses candidates and ensemble weights by validation AUC. Only after selection
do we generate 5,000 independent test rows (seed 43) and evaluate the winner.
Do not change settings in response to its test score.''')
    add('code', source.split("\n\nif __name__ == '__main__':", 1)[0])
    add('markdown', '''## Run once

Use a new output directory for training. To evaluate an existing completed run,
set `evaluate_only=True`; this reuses the same test data and never calls `fit()`.
It is not a new independent test.''')
    add('code', '''output = Path("AutoML_Random_Notebook")
evaluate_only = False
with threadpool_limits(limits=2):
    run(output, evaluate_only=evaluate_only)''')
    add('markdown', '''## Compare validation with test

AUC 0.5 is chance ranking. Log loss is lower for better probability estimates.
A gain on validation need not carry over to independent data. We do not rank
or retune candidates using the test scores. The report's leaderboard shows validation scores.''')
    add('code', '''from IPython.display import display, Image
summary = json.loads((output / "summary.json").read_text())
display(pd.DataFrame(summary["test_scores"]))
display(Image(filename=str(output / "validation-vs-test.png")))
print("Open", (output / "automl/README.html").resolve())''')
    nb = {'cells': cells, 'metadata': {'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'},
                                      'language_info': {'name': 'python'}}, 'nbformat': 4, 'nbformat_minor': 5}
    rendered = json.dumps(nb, indent=1) + '\n'
    files = {PAGE: page, ASSETS / SCRIPT.name: source, ASSETS / 'Random_Data.ipynb': rendered,
             ROOT / 'examples/notebooks/Random_Data.ipynb': rendered}
    stale = []
    for path, content in files.items():
        if not path.exists() or path.read_text() != content:
            stale.append(str(path.relative_to(ROOT)))
            if not check:
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(content)
    if stale and check:
        raise SystemExit('Stale random-data content:\n' + '\n'.join(stale))
    print('Random-data results, media, script, snippets and notebook checks passed.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', action='store_true')
    main(parser.parse_args().check)
