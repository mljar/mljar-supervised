"""Sync the IP tutorial with its measured script, outputs and feature table."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import textwrap

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / 'examples/scripts/binary_classifier_ip_addresses.py'
PAGE = ROOT / 'docs/docs/tutorials/ip-addresses.md'
ASSETS = ROOT / 'docs/docs/assets/ip-addresses'


def replace(page, name, content):
    start, end = f'<!-- ip-{name}:start -->', f'<!-- ip-{name}:end -->'
    before, rest = page.split(start, 1)
    _, after = rest.split(end, 1)
    return before + start + '\n' + content.strip() + '\n' + end + after


def main(check):
    source = SCRIPT.read_text()
    e = json.loads((ASSETS / 'evidence.json').read_text())
    assert hashlib.sha256(source.encode()).hexdigest() == e['source_script_sha256'], 'Refresh measurement evidence after changing the example.'
    for name, digest in e['asset_sha256'].items():
        assert hashlib.sha256((ASSETS / name).read_bytes()).hexdigest() == digest, name
    assert e['summary']['version'] == '1.4.0' and e['audit']['passed']
    page = PAGE.read_text()
    setup = source[source.index('    # Synthetic labels'):source.index('    print("Training input')]
    training = source[source.index('        automl = AutoML(\n'):source.index('\n    new_data =')]
    inputs = source[source.index('    new_data ='):source.index('    print("Prediction input:')]
    code = 'from pathlib import Path\nimport pandas as pd\nfrom supervised import AutoML\n\nresults_path = Path("AutoML_IP")\n'
    code += '\n' + textwrap.dedent(setup).strip() + '\n\n' + textwrap.dedent(training).strip()
    code += '\n\n' + textwrap.dedent(inputs).strip() + '\nprint(automl.predict(new_data.copy()))'
    compile(code, 'ip-tutorial-example', 'exec')
    page = replace(page, 'code', '```python\n' + code + '\n```')
    results = f"Recorded on **{e['recorded_on']}**, using released **MLJAR AutoML 1.4.0** and Python **{e['summary']['python']}** on Linux.\n\n"
    results += '| client_ip | request_count | Predicted class | probability_1 |\n| --- | ---: | ---: | ---: |\n'
    rows = list(csv.DictReader((ASSETS / 'predictions.csv').open()))
    for row in rows:
        address = f"`{row['client_ip']}`" if row['client_ip'] else '`<missing>`'
        results += f"| {address} | {row['request_count']} | {row['prediction']} | {float(row['probability_1']):.4f} |\n"
    results += '\nAll three labels and probabilities matched after fresh-process reload. '
    results += 'The saved feature values, fitting split, unchanged model files and input edge cases also passed the audit. '
    results += '[Measurement record](../assets/ip-addresses/evidence.json) · [Raw output](../assets/ip-addresses/run-output.txt).'
    page = replace(page, 'results', results)
    values = list(csv.DictReader((ASSETS / 'transformed-input.csv').open()))
    assert len(values) == 3 and list(values[0]) == e['audit']['model_input_columns']
    table = '| Model input column | IPv4: `192.0.2.200` | IPv6: `2001:db8::c8` | Missing IP |\n| --- | ---: | ---: | ---: |\n'
    for column in values[0]:
        table += '| `' + column + '` | ' + ' | '.join(f'{float(row[column]):g}' for row in values) + ' |\n'
    page = replace(page, 'features', table)
    stale = []
    for path, content in {PAGE: page, ASSETS / SCRIPT.name: source}.items():
        if not path.exists() or path.read_text() != content:
            stale.append(str(path.relative_to(ROOT)))
            if not check:
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(content)
    if stale and check:
        raise SystemExit('Stale IP tutorial content:\n' + '\n'.join(stale))
    print('IP tutorial script, snippet, predictions, transformed features and evidence checks passed.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', action='store_true')
    main(parser.parse_args().check)
