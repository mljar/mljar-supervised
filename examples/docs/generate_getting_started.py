"""Sync the Getting started code, download and recorded metrics; never train.

Run with --check in CI to detect drift between the script and documentation.
"""

import argparse
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PAGE = ROOT / "docs/docs/index.md"
ASSETS = ROOT / "docs/docs/assets/getting-started"
SOURCE = ROOT / "examples/scripts/getting_started_housing.py"


def replace(page, name, content):
    start, end = f"<!-- housing-{name}:start -->", f"<!-- housing-{name}:end -->"
    before, rest = page.split(start, 1)
    _, after = rest.split(end, 1)
    return before + start + "\n" + content + "\n" + end + after


def main(check):
    source = SOURCE.read_text()
    compile(source, str(SOURCE), "exec")
    code = source.split("# docs:example:start\n", 1)[1].split("# docs:example:end", 1)[0].strip()
    page = replace(PAGE.read_text(), "example", "```python\n" + code + "\n```")
    result = json.loads((ASSETS / "run-summary.json").read_text())
    if hashlib.sha256(SOURCE.read_bytes()).hexdigest() != result["script_sha256"]:
        raise SystemExit("The script changed since the recorded run; verify a new run before updating results.")
    page = replace(page, "results", (
        f"In our recorded run, training finished in **{result['training_seconds']:g} seconds** "
        f"and selected **{result['best_model']}**.\n\n"
        f"```text\nTest RMSE: ${result['test_rmse']:,.0f}\n```\n\n"
        "Your timings and scores can vary with hardware and dependency versions."
    ))
    stale = []
    for path, content in {PAGE: page, ASSETS / SOURCE.name: source}.items():
        if not path.exists() or path.read_text() != content:
            stale.append(str(path.relative_to(ROOT)))
            if not check:
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(content)
    if check and stale:
        raise SystemExit("Stale Getting started content: " + ", ".join(stale))
    print("Getting started code, download and recorded results are current.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    main(parser.parse_args().check)
