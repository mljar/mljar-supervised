"""Sync the app export script/snippets and verify recorded evidence; no training."""
import argparse
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ASSETS = ROOT / 'docs/docs/assets/prediction-apps'


def main(check):
    evidence = json.loads((ASSETS / 'evidence.json').read_text())
    for name, metadata in evidence['files'].items():
        if hashlib.sha256((ASSETS / name).read_bytes()).hexdigest() != metadata['sha256']:
            raise SystemExit('Recorded app artifact changed: ' + name)
    files = {}
    source = ROOT / 'examples/scripts/create_prediction_app.py'
    compile(source.read_text(), str(source), 'exec')
    if hashlib.sha256(source.read_bytes()).hexdigest() != evidence['export_script_sha256']:
        raise SystemExit('Validate the changed export script and update its evidence first.')
    files[ASSETS / source.name] = source.read_text()
    for kind, results, app, title in (
        ('classification', 'AutoML_Titanic/automl', 'Titanic_App', 'Titanic prediction demo'),
        ('regression', 'AutoML_Housing', 'Housing_App', 'California Housing prediction demo'),
    ):
        page = ROOT / f'docs/docs/tutorials/app-{kind}.md'
        start, end = '<!-- app-export:start -->', '<!-- app-export:end -->'
        before, rest = page.read_text().split(start, 1)
        _, after = rest.split(end, 1)
        code = f'from supervised import AutoML\n\nmodel = AutoML(results_path="{results}")\nmodel.app(path="{app}", title="{title}")'
        compile(code, kind, 'exec')
        files[page] = before + start + '\n```python\n' + code + '\n```\n' + end + after
    stale = []
    for path, content in files.items():
        if not path.exists() or path.read_text() != content:
            stale.append(str(path.relative_to(ROOT)))
            if not check:
                path.write_text(content)
    if check and stale:
        raise SystemExit('Stale app downloads/snippets: ' + ', '.join(stale))
    print('App export snippets, download, screenshots and recorded artifacts are current.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', action='store_true')
    main(parser.parse_args().check)
