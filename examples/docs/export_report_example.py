"""Export a saved report and capture its UI without training or changing scores.

Run with Python and Google Chrome installed. Example:
    python examples/docs/export_report_example.py \
        performance-results/rc21-example-report-20261202 \
        docs/docs/assets/report-guide --model 15_LightGBM
"""

import argparse
import base64
import hashlib
from html.parser import HTMLParser
import json
from pathlib import Path
import shutil
import subprocess
import tempfile
import time
from urllib.parse import unquote, urlsplit
from urllib.request import urlopen


def capture_section(chrome, page, destination, model, heading, width, height):
    """Scroll the real report in Chrome and capture its viewport via DevTools.

    Requires websocket-client only when --section-heading is requested. Chrome's
    command-line screenshot mode can produce blank images after page scrolling.
    """
    import websocket

    with tempfile.TemporaryDirectory(prefix="mljar-report-section-") as profile:
        process = subprocess.Popen([
            chrome, "--headless", "--disable-gpu", "--no-first-run",
            "--disable-background-networking", "--no-default-browser-check",
            "--hide-scrollbars", "--remote-debugging-port=0",
            f"--user-data-dir={profile}", "about:blank",
        ], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        connection = None
        try:
            port_file = Path(profile) / "DevToolsActivePort"
            deadline = time.monotonic() + 15
            while not port_file.exists():
                if time.monotonic() > deadline or process.poll() is not None:
                    raise RuntimeError("Chrome did not start its capture endpoint")
                time.sleep(0.1)
            port = int(port_file.read_text().splitlines()[0])
            with urlopen(f"http://127.0.0.1:{port}/json", timeout=10) as response:
                target = next(t for t in json.load(response) if t['type'] == 'page')
            connection = websocket.create_connection(target['webSocketDebuggerUrl'],
                                                     suppress_origin=True, timeout=30)
            sequence = 0

            def call(method, params=None):
                nonlocal sequence
                sequence += 1
                connection.send(json.dumps(dict(id=sequence, method=method, params=params or {})))
                while True:
                    result = json.loads(connection.recv())
                    if result.get('id') == sequence:
                        if 'error' in result:
                            raise RuntimeError(result['error'])
                        return result.get('result', {})

            call('Emulation.setDeviceMetricsOverride', dict(width=width, height=height,
                                                            deviceScaleFactor=1, mobile=False))
            call('Page.navigate', dict(url=page.as_uri()))
            selector = json.dumps(f'[aria-label="Open report for {model}"]')
            expression = f"""new Promise(resolve => {{
              const capture = () => {{
                document.querySelector({selector}).click();
                const h = [...document.querySelectorAll('h2,h3,h4')].find(
                  el => el.textContent.trim() === {json.dumps(heading)} && el.getClientRects().length);
                if (!h) return resolve(false);
                h.scrollIntoView({{block: 'start'}});
                window.scrollBy(0, -20);
                requestAnimationFrame(() => requestAnimationFrame(() => resolve(true)));
              }};
              if (document.readyState === 'complete') capture();
              else window.addEventListener('load', capture, {{once: true}});
            }})"""
            ready = call('Runtime.evaluate', dict(expression=expression, awaitPromise=True,
                                                   returnByValue=True))
            if not ready.get('result', {}).get('value'):
                raise RuntimeError(f"Visible report section not found: {heading}: {ready}")
            result = call('Page.captureScreenshot', dict(format='png', captureBeyondViewport=False))
            destination.write_bytes(base64.b64decode(result['data']))
        finally:
            if connection:
                connection.close()
            process.terminate()
            process.wait(timeout=10)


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
    parser.add_argument("--width", type=int, default=840)
    parser.add_argument("--section-heading", help="Capture a visible model section by its exact heading.")
    parser.add_argument("--section-height", type=int, default=1000)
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
    captures = [
        ("leaderboard", args.leaderboard_height, html),
        ("model", args.model_height, html.replace("</body>", click + "</body>")),
    ]
    if args.section_heading:
        if args.section_heading not in html:
            raise ValueError(f"Missing section heading: {args.section_heading}")
        captures.append(("section", args.section_height, html))
    with tempfile.TemporaryDirectory(prefix="mljar-docs-report-") as temporary:
        temporary = Path(temporary)
        for name, height, markup in captures:
            page = temporary / f"{name}.html"
            page.write_text(markup)
            if name == "section":
                capture_section(args.chrome, page, output / "section.png", args.model,
                                args.section_heading, args.width, height)
                continue
            command = [
                args.chrome, "--headless", "--disable-gpu",
                "--disable-background-networking", "--no-first-run",
                "--no-default-browser-check", "--hide-scrollbars",
                "--force-device-scale-factor=1", "--virtual-time-budget=1500",
                f"--user-data-dir={temporary / name}",
                f"--window-size={args.width},{height}",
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
        "capture_width": args.width,
        "section_heading": args.section_heading,
        "capture_heights": {name: height for name, height, _ in captures},
        "screenshot_sha256": {name: hashlib.sha256((output / (name + '.png')).read_bytes()).hexdigest()
                              for name, _, _ in captures},
    })
    (output / "evidence.json").write_text(json.dumps(evidence, indent=2) + "\n")
    print(f"Exported report, {len(links.paths)} dependencies, and {len(captures)} screenshots to {output}")


if __name__ == "__main__":
    main()
