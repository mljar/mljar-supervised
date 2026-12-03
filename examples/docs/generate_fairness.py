"""Synchronize fairness notebooks, downloads, snippets and measured result tables.

This standard-library maintainer command never trains models. Use --check in CI.
Edit examples/scripts/*fairness.py and docs/docs/tutorials/fairness-*.md, then run
this generator. Evidence is refreshed separately from an audited published run.
"""

import argparse
import hashlib
import json
from pathlib import Path
import textwrap

ROOT = Path(__file__).resolve().parents[2]
EXAMPLES = [
    ('binary', 'binary-classification', 'binary_classifier_adult_fairness'),
    ('multiclass', 'multiclass-classification', 'multi_class_drug_fairness'),
    ('regression', 'regression', 'regression_housing_fairness'),
]


def replace(page, name, content):
    start, end = f'<!-- fairness-{name}:start -->', f'<!-- fairness-{name}:end -->'
    before, rest = page.split(start, 1)
    _, after = rest.split(end, 1)
    return before + start + '\n' + content.strip() + '\n' + end + after


def results(slug, evidence):
    m, audit, resources = evidence['metrics'], evidence['audit'], evidence['resources']
    row, test = m['selected_validation_row'], m['held_out']
    regression = slug == 'regression'
    threshold = 0.9 if regression else 0.8
    score_name, key = ('MAE ($) ↓', 'mae') if regression else ('Log loss ↓', 'log_loss')
    labels = ['mae'] if regression else list(test['ratios'])
    task_value = lambda v: f'{v:,.2f}' if regression else f'{v:.5f}'
    text = f"Recorded on {evidence['recorded_on']} with published **1.4.0**, Python {m['python']}, Linux, two CPU threads. "
    text += f"There were **{m['train_rows']:,} training rows**, **{m['test_rows']:,} held-out rows**, and **{len(m['features'])} input columns**.\n\n"
    text += f"Selected model: **`{row['name']}`**.\n\n"
    text += '| Measure | Validation | Held-out test |\n| --- | ---: | ---: |\n'
    text += f"| {score_name} | {task_value(row['metric_value'])} | {task_value(test[key])} |\n"
    for label in labels:
        title = 'Group MAE ratio' if regression else ('Positive-prediction ratio' if slug == 'binary' else f'Ratio: `{label}`')
        test_key = 'group_loss_ratio' if regression else label
        text += f"| {title} | {audit['validation_ratios'][label]:.4f} | {test['ratios'][test_key]:.4f} |\n"
    test_pass = all(v is not None and v > threshold for v in test['ratios'].values())
    text += f"| All configured ratios > {threshold} | {'Pass' if row['is_fair'] else 'Fail'} | {'Pass' if test_pass else 'Fail'} |\n\n"
    if slug == 'multiclass':
        text += '**No candidate passed every validation fairness check in this run.** AutoML still returned a model; this is not a successful fairness constraint result.\n\n'
    elif row['is_fair'] and not test_pass:
        text += '**The selected model passed on validation and failed on the held-out test set.** The screenshot below describes validation only.\n\n'
    if slug == 'binary':
        text += f"The saved classification threshold is **{m['prediction_threshold']:.6f}**. Held-out AUC is **{test['auc']:.5f}**; accuracy is **{test['accuracy']:.2%}**.\n\n"
        text += 'This selection can have worse log loss than a candidate that fails the fairness check: predictive performance is compared within the eligible set.\n\n'
    if slug == 'multiclass':
        text += f"Held-out accuracy is **{test['accuracy']:.2%}**. The report includes a separate comparison for each of the three classes.\n\n"
    text += '### Group sizes and outcomes\n\n'
    text += '| Group' + (' / predicted class' if slug == 'multiclass' else '') + ' | CV rows | CV ' + ('MAE ($)' if regression else 'selection rate') + ' | Test rows | Test ' + ('MAE ($)' if regression else 'selection rate') + ' |\n'
    text += '| --- | ---: | ---: | ---: | ---: |\n'
    for val, held in zip(audit['validation_groups'], test['groups']):
        assert val['group'] == held['group']
        for label in labels:
            title = val['group'] + (f' / `{label}`' if slug == 'multiclass' else '')
            v, t = val[label], held['mae' if regression else f'selection_rate_{label}']
            number = lambda x: f'{x:,.2f}' if regression else f'{x:.2%}'
            text += f"| {title} | {val['rows']:,} | {number(v)} | {held['rows']:,} | {number(t)} |\n"
    text += f"\n`fit()` took **{m['fit_wall_seconds']:.1f} s**; the original process took **{resources['total_process_wall_seconds']:.1f} s**, "
    text += f"including imports, reporting and reload. Sampled combined process RSS peaked at **{resources['sampled_peak_parent_plus_children_rss_bytes']/1024**3:.2f} GiB**. "
    text += 'The host was an Intel Core i9-10980XE Linux server with about 251 GiB RAM. These are server measurements, not laptop requirements. '
    text += 'RSS was sampled every 0.1 seconds, may double-count shared pages, and may miss short peaks. '
    text += ('Package installation and the cached California Housing download are excluded. ' if regression else 'Package installation and the UCI CSV download are excluded. ')
    text += 'The training budget is not a strict whole-process time limit.\n\n'
    text += 'This example passed source-row, fold, metric and fresh-process reload checks. '
    text += f"See the [evidence](../assets/fairness-{slug}/evidence.json), [training log](../assets/fairness-{slug}/training-log.txt), "
    text += f"and [final evaluation](../assets/fairness-{slug}/evaluation-log.txt). Scores can vary with dependencies and time-limited candidate completion."
    return text


def notebook(source, page, slug):
    cells = []
    def add(kind, text):
        entry = dict(cell_type=kind, id=f'fairness-{slug}-{len(cells):02d}', metadata={}, source=text.strip() + '\n')
        if kind == 'code':
            compile(text, entry['id'], 'exec')
            entry.update(execution_count=None, outputs=[])
        cells.append(entry)
    title = page.splitlines()[0]
    add('markdown', title + '\n\nA complete CPU example for published MLJAR AutoML 1.4.0. '
        'It reserves a test set, trains using ordinary 8-fold CV, and compares validation with held-out group metrics. '
        f'Read the [tutorial](https://supervised.mljar.com/tutorials/fairness-{dict(binary="binary-classification", multiclass="multiclass-classification", regression="regression")[slug]}/) for dataset definitions and limitations.')
    add('markdown', '''## Set up

Install into this notebook's environment before launching it:

```bash
python -m pip install 'mljar-supervised==1.4.0' jupyterlab
python -m jupyterlab
```

Run the cells in order. The example uses two CPU threads and a 120-second training
budget, plus loading, reporting, and reload time. It does not need a GPU.
The next cell defines dataset loading, evaluation, and audit helpers; it does not
start training. No external helper script is required.''')
    definitions = source.split('\n\nif __name__ == "__main__":', 1)[0]
    add('code', definitions + '\nfrom IPython.display import display\n')
    add('markdown', '''## Train, then evaluate

Use a new output directory for each training run. Do not select a model or change
thresholds using the test scores. If an already completed run only needs its
evaluation repeated, use `evaluate_only=True`; that loads saved models without
calling `fit()` again.''')
    add('code', f'''output = Path("AutoML_Fairness_{slug}_Notebook").resolve()
data_path = Path("data/fairness_{slug}.csv").resolve()
run(output, data_path, budget=120)''')
    add('markdown', '''## Read the results

The selected row reports validation measurements. `held_out` contains evaluation
on the untouched test rows. A fairness ratio near one compares group quantities;
it does not guarantee a model is appropriate for a decision. A model may be
returned even if its validation fairness check fails.''')
    add('code', '''summary = json.loads((output / "summary.json").read_text())
display(pd.DataFrame([summary["selected_validation_row"]]))
display(pd.DataFrame(summary["held_out"]["groups"]))
print("Held-out ratios:", summary["held_out"]["ratios"])
print("Reload difference:", summary["reload_max_absolute_difference"])''')
    add('markdown', '## Open the validation report\n\nClick a model to inspect it. The report shows validation results; the test results are above. Wide report tables can be scrolled horizontally.')
    add('code', '''from IPython.display import IFrame, display

display(IFrame(src=str(output.relative_to(Path.cwd()) / "automl/README.html"), width="100%", height=850))''')
    return dict(cells=cells, metadata={'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'},
                                    'language_info': {'name': 'python'}}, nbformat=4, nbformat_minor=5)


def main(check):
    stale = []
    for slug, page_slug, stem in EXAMPLES:
        script = ROOT / 'examples/scripts' / f'{stem}.py'
        page_path = ROOT / 'docs/docs/tutorials' / f'fairness-{page_slug}.md'
        assets = ROOT / 'docs/docs/assets' / f'fairness-{slug}'
        source, page = script.read_text(), page_path.read_text()
        compile(source, str(script), 'exec')
        evidence = json.loads((assets / 'evidence.json').read_text())
        if hashlib.sha256(source.encode()).hexdigest() != evidence['source_script_sha256']:
            raise ValueError(f'{stem}: script changed after the recorded audit; refresh evidence deliberately.')
        media = json.loads((assets / 'media-evidence.json').read_text())
        for filename, digest in [('report.html', media['report_sha256']), ('section.png', media['screenshot_sha256']['section'])]:
            if hashlib.sha256((assets / filename).read_bytes()).hexdigest() != digest:
                raise ValueError(f'{slug}: changed report artifact {filename}')
        assert evidence['audit']['passed'] and evidence['metrics']['version'] == '1.4.0'
        training = source[source.index('        automl = AutoML(\n'):source.index('        started = time.monotonic()')]
        training = textwrap.dedent(training).rstrip()
        page = replace(page, 'code', 'The complete script prepares the split first, then configures AutoML as follows:\n\n'
                       + '```python\n' + training + '\n'
                       + 'automl.fit(X_train.copy(), y_train.copy(), sensitive_features=S_train.copy())\n```')
        page = replace(page, 'results', results(slug, evidence))
        page = replace(page, 'media', f'''### Validation report

![Selected model's validation group comparison](../assets/fairness-{slug}/section.png)

The report's “fair”/“unfair” labels refer only to its configured validation check.
{'This image shows the `never_used` class; the report contains all three classes.' if slug == 'multiclass' else ''}
[Open the full interactive report](../assets/fairness-{slug}/report.html) to inspect
all candidates and metrics. Wide tables scroll horizontally.
[Capture provenance](../assets/fairness-{slug}/media-evidence.json).''')
        rendered = json.dumps(notebook(source, page, slug), indent=1, ensure_ascii=False) + '\n'
        files = {page_path: page, assets / f'{stem}.py': source,
                 assets / f'{stem}.ipynb': rendered, ROOT / 'examples/notebooks' / f'{stem}.ipynb': rendered}
        for path, content in files.items():
            if not path.exists() or path.read_text() != content:
                stale.append(str(path.relative_to(ROOT)))
                if not check:
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.write_text(content)
    if check and stale:
        raise SystemExit('Out of date:\n' + '\n'.join(stale))
    print('Fairness examples synchronized.' if not check else 'Fairness examples and evidence checks passed.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', action='store_true')
    main(parser.parse_args().check)
