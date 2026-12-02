"""Export a saved report and capture its UI without training or changing scores.

Run with Python and Google Chrome installed. Example:
    python examples/docs/export_report_example.py \
        performance-results/rc21-example-report-20261202 \
        docs/docs/assets/report-guide --model 15_LightGBM
"""

import argparse
import hashlib
from html.parser import HTMLParser
import json
from pathlib import Path
import shutil
import subprocess
import tempfile
from urllib.parse import unquote, urlsplit


class Links(HTMLParser):
    def __init__(self):
        super().__init__()
        self.paths = set()

    def handle_starttag(self, tag, attrs):
        for key, value in attrs:
            if key not in {"href", "src"} or not value:
                continue
            url = urlsplit(value)
            if not url.scheme and not url.netloc and url.path:
                self.paths.add(unquote(url.path))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--model", required=True)
    parser.add_argument("--results-dir", default="AutoML")
    parser.add_argument("--leaderboard-height", type=int, default=760)
    parser.add_argument("--model-height", type=int, default=1030)
    parser.add_argument(
        "--description",
        default="Saved RC21 run displayed with the report design shipped in 1.4.0; no retraining.",
    )
    parser.add_argument("--chrome", default="google-chrome")
    args = parser.parse_args()
    source = (args.run / args.results_dir).resolve()
    report = source / "README.html"
    html = report.read_text()
    model_label = f'aria-label="Open report for {args.model}"'
    if model_label not in html:
        raise ValueError(f"Model {args.model!r} is absent from the saved report")
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(report, output / "report.html")
    links = Links()
    links.feed(html)
    for relative in sorted(links.paths):
        dependency = (source / relative).resolve()
        if not dependency.is_relative_to(source) or not dependency.is_file():
            raise ValueError(f"Missing or unsafe report dependency: {relative}")
        destination = output / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(dependency, destination)

    # Open a model using the report's own navigation. Only the temporary capture
    # page gets this script; the published report is copied byte for byte.
    selector = json.dumps(f'[aria-label="Open report for {args.model}"]')
    click = f"<script>document.querySelector({selector}).click();</script>"
    with tempfile.TemporaryDirectory(prefix="mljar-docs-report-") as temporary:
        temporary = Path(temporary)
        for name, height, markup in [
            ("leaderboard", args.leaderboard_height, html),
            ("model", args.model_height, html.replace("</body>", click + "</body>")),
        ]:
            page = temporary / f"{name}.html"
            page.write_text(markup)
            command = [
                args.chrome, "--headless", "--disable-gpu",
                "--disable-background-networking", "--no-first-run",
                "--no-default-browser-check", "--hide-scrollbars",
                "--force-device-scale-factor=1", "--virtual-time-budget=1500",
                f"--user-data-dir={temporary / name}",
                f"--window-size=840,{height}",
                f"--screenshot={output / (name + '.png')}", page.as_uri(),
            ]
            subprocess.run(command, check=True, capture_output=True, timeout=60)
    summary = json.loads((args.run / "summary.json").read_text())
    evidence = {key: summary[key] for key in [
        "dataset", "version", "commit", "train_rows", "test_rows",
        "features", "cpu_threads", "training_budget_seconds",
    ]}
    evidence.update({
        "description": args.description,
        "model": args.model,
        "capture_browser": subprocess.check_output([args.chrome, "--version"], text=True).strip(),
        "report_sha256": hashlib.sha256(report.read_bytes()).hexdigest(),
        "capture_width": 840,
    })
    (output / "evidence.json").write_text(json.dumps(evidence, indent=2) + "\n")
    print(f"Exported report, {len(links.paths)} dependencies, and two screenshots to {output}")


if __name__ == "__main__":
    main()
