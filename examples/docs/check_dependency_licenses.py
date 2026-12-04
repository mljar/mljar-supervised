"""Check release dependency/license review coverage offline; do not resolve or install."""
import ast
import hashlib
import json
import re
from pathlib import Path

from packaging.requirements import Requirement
from packaging.utils import canonicalize_name

ROOT = Path(__file__).resolve().parents[2]
ASSETS = ROOT / 'docs/docs/assets/acknowledgments'


def main():
    review = json.loads((ASSETS / 'dependency-license-inventory.json').read_text())
    assert review['mljar_version'] == '1.4.0'
    previous = review['previous_review']
    assert hashlib.sha256((ASSETS / previous['file']).read_bytes()).hexdigest() == previous['sha256']
    for name, digest in review['declaration_files'].items():
        contents = (ROOT / name).read_bytes()
        if name == 'setup.py':
            # Preserve the 1.4.0 review while allowing a package-version-only bump.
            # Every dependency, extra and other declaration remains hash checked.
            contents = re.sub(
                rb'(?m)^    version="[^"]+",$',
                f'    version="{review["mljar_version"]}",'.encode(),
                contents,
                count=1,
            )
        assert hashlib.sha256(contents).hexdigest() == digest, f'{name} changed: reconcile the release review.'
    packages = {canonicalize_name(p['package']): p for p in review['packages']}
    assert len(packages) == len(review['packages'])
    requirements = [Requirement(s) for s in review['release_requires_dist']]
    for req in requirements + [Requirement(s) for s in review['development_requirements']]:
        package = packages[canonicalize_name(req.name)]
        assert req.specifier.contains(package['reviewed_version']), str(req)
    assert {canonicalize_name(p) for p in review['release_external_imports'].values()} <= set(packages)
    # Compare both base requirements and every extra, including platform markers.
    def key(text):
        req = Requirement(text)
        return canonicalize_name(req.name), str(req.specifier), str(req.marker or '')
    base = {key(s) for s in (ROOT / 'requirements.txt').read_text().splitlines() if s.strip() and not s.startswith('#')}
    assert base == {key(str(q)) for q in requirements if not q.marker or 'extra' not in str(q.marker)}
    tree = ast.parse((ROOT / 'setup.py').read_text())
    bindings = {}
    def literal(node):
        if isinstance(node, ast.Name): return bindings[node.id]
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add): return literal(node.left) + literal(node.right)
        if isinstance(node, ast.Dict): return {literal(k): literal(v) for k, v in zip(node.keys, node.values)}
        return ast.literal_eval(node)
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == 'TFM_REQUIREMENTS' for t in node.targets):
            bindings['TFM_REQUIREMENTS'] = literal(node.value)
    setup = next(n for n in ast.walk(tree) if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == 'setup')
    extras = literal(next(k.value for k in setup.keywords if k.arg == 'extras_require'))
    assert set(extras) == set(review['release_provides_extra'])
    for extra, values in extras.items():
        expected = {key(s) for s in values}
        actual = {(canonicalize_name(q.name), str(q.specifier), '') for q in requirements
                  if q.marker and 'extra' in str(q.marker) and q.marker.evaluate({'extra': extra})}
        assert expected == actual, extra
    source = ast.parse((ROOT / 'supervised/algorithms/sdm.py').read_text())
    checkpoints = next(ast.literal_eval(n.value) for n in source.body if isinstance(n, ast.Assign)
                       and any(isinstance(t, ast.Name) and t.id == 'CHECKPOINTS' for t in n.targets))
    assert set(checkpoints.values()) == {(m['repository'], m['revision']) for m in review['models']}
    shipped = review['release_artifact']['reviewed_files']
    for name in ['LICENSE', 'LICENSE-pytabkit.txt']:
        metadata = next(v for k, v in shipped.items() if k.endswith('/' + name))
        assert hashlib.sha256((ROOT / name).read_bytes()).hexdigest() == metadata['sha256']
    page = (ROOT / 'docs/docs/acknowledgments.md').read_text()
    for package in packages.values():
        url = f"https://pypi.org/project/{package['package']}/{package['reviewed_version']}/"
        assert url in page, url
        assert package['metadata_review_date'] == review['review_date']
    assert 'MLJAR AutoML 1.4.0**' in page
    assert '4 December 2026' in page
    print(f"License review: {len(packages)} package entries, release requirements/extras, model revisions, notices and documentation links agree.")


if __name__ == '__main__':
    main()
