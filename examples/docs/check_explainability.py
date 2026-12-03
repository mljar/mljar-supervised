"""Verify recorded explanation images without requiring the original model runs."""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
assets = ROOT / 'docs/docs/assets/explainability'
evidence = json.loads((assets / 'evidence.json').read_text())
for name, record in evidence['files'].items():
    actual = hashlib.sha256((assets / name).read_bytes()).hexdigest()
    if actual != record['sha256']:
        raise SystemExit(f'Recorded explanation image changed: {name}')
print(f"Verified {len(evidence['files'])} recorded explanation images.")
