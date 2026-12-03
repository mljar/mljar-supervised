"""Sync the Titanic tutorial, standalone download and notebook; never train.

Edit the Python example and tutorial prose, then regenerate. --check is for CI.
"""

import argparse
import hashlib
import json
from pathlib import Path
import re
import textwrap

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / 'examples/scripts/binary_classifier_Titanic.py'
PAGE = ROOT / 'docs/docs/tutorials/titanic.md'
ASSETS = ROOT / 'docs/docs/assets/titanic'


def replace(page, name, content):
    start, end = f'<!-- titanic-{name}:start -->', f'<!-- titanic-{name}:end -->'
    before, rest = page.split(start, 1)
    _, after = rest.split(end, 1)
    return before + start + '\n' + content.strip() + '\n' + end + after


def notebook(source):
    cells = []
    def add(kind, content):
        item = dict(cell_type=kind, id=f'titanic-{len(cells):02d}', metadata={}, source=content.strip() + '\n')
        if kind == 'code':
            compile(content, item['id'], 'exec')
            item.update(execution_count=None, outputs=[])
        cells.append(item)
    add('markdown', '''# Classify Titanic passengers with MLJAR AutoML 1.4.0

Use known labels, keep shared tickets together, compare models, and inspect the
report. This notebook is self-contained and uses the same code as the
[full tutorial](https://supervised.mljar.com/tutorials/titanic/).

Install into this notebook's environment before launching it:

```bash
python -m pip install 'mljar-supervised==1.4.0' jupyterlab
python -m jupyterlab
```

Run the cells in order. The example uses two CPU threads, no GPU, and a 120-second
training budget. Total time also includes imports, reports, evaluation, and reload.''')
    helpers = source[source.index('import argparse'):source.index('def run(')]
    add('code', helpers + '\nfrom IPython.display import display, Image, IFrame\n')
    add('markdown', '''## 1. Load known labels

Use a new output directory when training. The source CSV is pinned and checked
against its SHA-256. The 891 labeled rows contain 342 survivors. Seven selected
inputs omit the outcome, passenger ID, name, cabin and ticket. Ticket is used
only for split grouping. Age and embarkation have missing values; AutoML fits
preprocessing within training folds.

For an already completed run, set `evaluate_only=True` and its existing output
directory to repeat evaluation without retraining AutoML.''')
    add('code', '''output = Path("AutoML_Titanic_Notebook")
data_path = Path("data/titanic-train.csv")
budget = 120
evaluate_only = False
thread_limits = threadpool_limits(limits=2)''')
    body = source.split('def run(output, data_path, budget, evaluate_only=False):\n', 1)[1].split("\n\nif __name__ == '__main__':", 1)[0]
    # The reload subprocess string intentionally contains unindented code.
    body = '\n'.join(line[4:] if line.startswith('    ') else line for line in body.splitlines())
    blocks = [b.strip() for b in re.split(r'(?m)(?=^# Step \d+\.)', body) if b.strip()]
    assert len(blocks) == 6
    add('code', blocks[0] + '\ndisplay(X.head())')
    descriptions = [
        '''## 2. Keep shared tickets together

Reserve the first of five fixed stratified group splits: 712 training rows and
179 held-out rows. Within training, use three custom CV folds, also grouped by
ticket. This is ordinary grouped CV, not nested validation. Tickets are an
imperfect proxy: relatives with different tickets may cross boundaries.''',
        '''## 3. Train and compare models

Explain mode compares Baseline, Decision Tree, Linear and LightGBM, and can build
an ensemble. The three custom splits override Explain's automatic 75%/25% split.
Validation selects models; test labels are not passed to AutoML.''',
        '''## 4. Evaluate the held-out passengers

Log loss evaluates probabilities (lower is better). AUC evaluates ranking
(higher is better). Accuracy, precision and recall use a fixed 0.5 threshold.
The baseline predicts the training survivor fraction for every passenger.
These are not Kaggle leaderboard results. Do not select another model or
threshold from these test results.''',
        '''## 5. Check saved-model inference

The next cell compares all test probabilities after loading the saved model in a
fresh Python interpreter. `new_passengers.csv` contains three held-out examples
without labels, not independently collected data. Keep the entire `automl` folder.''',
        '''## 6. Read the report

The report shows validation scores, not the held-out metrics above. Click any
model row to inspect its settings and explanations. The ensemble report lists
members and weights. Feature importance describes model reliance, not causation.
The summary saves the environment, split sizes, test scores and reload comparison.''',
    ]
    for i, block in enumerate(blocks[1:]):
        add('markdown', descriptions[i])
        extra = ''
        if i == 2:
            extra = '\ndisplay(Image(filename=str(output / "confusion-matrix.png")))'
        if i == 4:
            extra = '\nthread_limits.restore_original_limits()\ndisplay(IFrame(src=str(output.relative_to(Path.cwd()) / "automl/README.html"), width="100%", height=850))'
        add('code', block + extra)
    add('markdown', '''## Data and next steps

The [source and dataset review](https://supervised.mljar.com/assets/titanic/dataset-review/)
document the pinned training file and cross-check with Seaborn's copy. No external
test-label file is used. This historical sample does not establish performance
on future events or different populations.

For new inputs, use the same seven columns and map `Pclass` to `First`, `Second`,
or `Third`. Call `predict_proba()[:, 1]` and threshold at 0.5 to match this notebook.
`predict()` instead uses a threshold chosen from validation data.''')
    return dict(cells=cells, metadata={'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'},
                                    'language_info': {'name': 'python'}}, nbformat=4, nbformat_minor=5)


def main(check):
    source, page = SCRIPT.read_text(), PAGE.read_text()
    e = json.loads((ASSETS / 'evidence.json').read_text())
    if hashlib.sha256(source.encode()).hexdigest() != e['source_script_sha256']:
        raise ValueError('Example changed after measurement; refresh evidence deliberately.')
    media = json.loads((ASSETS / 'media-evidence.json').read_text())
    for name, digest in [('report.html', media['report_sha256'])] + [(n+'.png', v) for n,v in media['screenshot_sha256'].items()]:
        assert hashlib.sha256((ASSETS/name).read_bytes()).hexdigest() == digest, name
    assert e['audit']['passed'] and e['metrics']['version'] == '1.4.0'
    code = source[source.index('        automl = AutoML(\n'):source.index('        started = time.monotonic()')]
    code = textwrap.dedent(code).strip() + '\nautoml.fit(X_train.copy(), y_train.copy(), cv=cv)'
    page = replace(page, 'code', '```python\n' + code + '\n```')
    m, resources = e['metrics'], e['resources']
    a, b = m['scores']['automl'], m['scores']['baseline']
    results = f"Recorded on **{e['recorded_on']}**, using published **1.4.0** and Python **{m['python']}**, outside the source checkout's import path.\n\n"
    results += '| Held-out measure | Baseline | AutoML |\n| --- | ---: | ---: |\n'
    for title, key in [('Log loss ↓','log_loss'), ('AUC ↑','auc'), ('Accuracy at 0.5 ↑','accuracy'), ('Precision at 0.5 ↑','precision'), ('Recall at 0.5 ↑','recall')]:
        fmt = lambda x: f'{x:.2%}' if key in ['accuracy','precision','recall'] else f'{x:.5f}'
        results += f'| {title} | {fmt(b[key])} | {fmt(a[key])} |\n'
    tn, fp = a['confusion_matrix'][0]
    fn, tp = a['confusion_matrix'][1]
    results += f'\nAt 0.5, the model correctly classified **{tn+tp} of {m["test_rows"]} passengers**. '
    results += f'It predicted non-survival for **{fn} survivors**, and survival for **{fp} non-survivors**.\n\n'
    results += f'AutoML selected **{m["selected_validation_row"]["name"]}**, with validation log loss **{m["selected_validation_row"]["metric_value"]:.5f}**. '
    results += 'Its weights are ' + ', '.join(f'**{weight:.2%} `{name}`**' for name,weight in e['audit']['ensemble_weights'].items()) + '.\n\n'
    results += f'Time in `fit()`: **{m["fit_wall_seconds"]:.1f} s**. Total process time: **{resources["total_process_wall_seconds"]:.1f} s**. '
    results += f'Sampled peak combined RSS: **{resources["sampled_peak_parent_plus_children_rss_bytes"]/1024**3:.2f} GiB**. '
    results += 'Measured on an Intel Core i9-10980XE Linux server with about 251 GiB host RAM, using two CPU threads. '
    results += 'Total time includes startup and reload, with the CSV cached; installation and download are excluded. '
    results += 'RSS was sampled every 0.1 seconds and may double-count shared pages or miss short peaks. These are server measurements, not laptop requirements.\n\n'
    results += 'Probabilities reproduced exactly after reload. The saved source rows, ticket-group separation, fold scores, ensemble blend and test metrics passed the audit. '
    results += '[Measurement record](../assets/titanic/evidence.json) · [Raw output](../assets/titanic/run-output.txt). '
    results += 'Timings and scores may vary with dependencies and time-limited training.'
    page = replace(page, 'results', results)
    name = media['model']
    page = replace(page, 'model', f'The screenshot below opens **`{name}`**, the Linear member of the ensemble. '
                   'Its model page shows the training settings and custom validation. The ensemble combines this model’s probabilities with LightGBM’s.')
    rendered = json.dumps(notebook(source), indent=1, ensure_ascii=False) + '\n'
    files = {PAGE:page, ASSETS/SCRIPT.name:source, ASSETS/'Titanic.ipynb':rendered,
             ROOT/'examples/notebooks/Titanic.ipynb':rendered}
    stale = []
    for path, content in files.items():
        if not path.exists() or path.read_text() != content:
            stale.append(str(path.relative_to(ROOT)))
            if not check:
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(content)
    if stale and check:
        raise SystemExit('Stale Titanic content:\n' + '\n'.join(stale))
    print('Titanic notebook, downloads, snippets, results and media checks passed.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', action='store_true')
    main(parser.parse_args().check)
